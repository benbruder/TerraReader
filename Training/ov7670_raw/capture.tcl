set out_dir      "C:/Users/Ben/Documents/Quartus Projects/IPFInalProject/Training/ov7670_raw"
set counter_file [file join $out_dir "batch_counter.txt"]
file mkdir $out_dir

# Set to 1 once pio_freeze (0x04000000) and pio_frozen (0x04000010) are in Qsys.
# Set to 0 if you are still freezing manually with SW[0].
set USE_PIO_FREEZE 1

set ADDR_SDRAM  0x00000000
set ADDR_FREEZE 0x04000000
set ADDR_FROZEN 0x04000010
set FRAME_BYTES 614400

set mpath [lindex [get_service_paths master] 0]
open_service master $mpath
puts "Connected to JTAG Master: $mpath"

# Reads the next batch number from batch_counter.txt (or scans existing .bin files if missing)
# and persists batch_num + 1 immediately so restarts or aborted snaps never reuse an ID.
proc reserve_batch_num {} {
    global out_dir counter_file
    set next_batch 1

    if {[file exists $counter_file]} {
        set fh [open $counter_file "r"]
        set raw [string trim [read $fh]]
        close $fh
        if {[scan $raw "%d" parsed] == 1 && $parsed >= 1} {
            set next_batch $parsed
        }
    }

    # Safety floor: ensure we never collide with existing ov7670_<batch>_<snap>.bin files
    foreach f [glob -nocomplain -directory $out_dir "ov7670_*_*.bin"] {
        set tail [file tail $f]
        if {[regexp {^ov7670_([0-9]+)_[0-9]+\.bin$} $tail -> bstr]} {
            if {[scan $bstr "%d" bnum] == 1 && $bnum >= $next_batch} {
                set next_batch [expr {$bnum + 1}]
            }
        }
    }

    set fh [open $counter_file "w"]
    puts $fh [expr {$next_batch + 1}]
    close $fh

    return $next_batch
}

proc _freeze_buf0 {} {
    global mpath ADDR_FREEZE ADDR_FROZEN
    master_write_32 $mpath $ADDR_FREEZE 1
    for {set i 0} {$i < 100} {incr i} {
        set status [master_read_32 $mpath $ADDR_FROZEN 1]
        if {[expr {$status & 1}] == 1} {
            return 1
        }
        after 10
    }
    master_write_32 $mpath $ADDR_FREEZE 0
    return 0
}

proc snap {{count 5} {delay_ms 1000}} {
    global mpath out_dir USE_PIO_FREEZE ADDR_SDRAM ADDR_FREEZE FRAME_BYTES

    set batch_num [reserve_batch_num]
    puts "=== Starting batch [format %04d $batch_num] ($count snaps, ${delay_ms}ms gap) ==="

    for {set s 1} {$s <= $count} {incr s} {
        set fname [format "%s/ov7670_%04d_%d.bin" $out_dir $batch_num $s]

        if {$USE_PIO_FREEZE} {
            if {![_freeze_buf0]} {
                puts "ERROR: Timed out waiting for Buffer 0 lock on snap $s/$count."
                return
            }
        }

        puts "  \[$s/$count\] Dumping [file tail $fname]..."
        set err [catch {master_read_to_file $mpath $fname $ADDR_SDRAM $FRAME_BYTES} msg]

        if {$USE_PIO_FREEZE} {
            master_write_32 $mpath $ADDR_FREEZE 0
        }

        if {$err} {
            puts "ERROR during snap $s/$count: $msg"
            return
        }

        if {$s < $count} {
            after $delay_ms
        }
    }

    puts "=== Finished batch [format %04d $batch_num] ==="
}