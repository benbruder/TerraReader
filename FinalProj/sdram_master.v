module sdram_master (
    input  wire        clk,
    input  wire        reset,

    // Frame Sync Anchors (cam_vsync 2-FF synced in main.v)
    input  wire        cam_vsync,
    input  wire        vga_vsync,

    // Avalon-MM Master Interface (To Qsys SDRAM)
    input  wire        avl_waitrequest,
    input  wire [15:0] avl_readdata,
    input  wire        avl_readdatavalid,
    output wire [25:0] avl_address,
    output reg         avl_read,
    output reg         avl_write,
    output wire [15:0] avl_writedata,
    output reg         bus_frozen,

    // Camera Write FIFO Interface
    input  wire [9:0]  wr_fifo_usedw,
    input  wire        wr_fifo_empty, // NEW: connect to cam_fifo_empty in main.v
    input  wire [15:0] wr_fifo_q,
    output reg         wr_fifo_rdreq,

    // VGA Read FIFO Interface
    input  wire [9:0]  rd_fifo_usedw,
    output reg         rd_fifo_wrreq,
    output reg  [15:0] rd_fifo_data,
    output reg         rd_fifo_sclr   // NEW: connect to vga_fifo sclr in main.v
);

    reg [25:0] write_address = 26'd0;
    reg [25:0] read_address  = 26'd0;
    reg [9:0]  burst_count   = 10'd0;
    reg [9:0]  pending_reads = 10'd0;
    reg [15:0] boot_delay    = 16'd0;

    // Debounced camera VSYNC & edge-latched frame sync flags
    reg [11:0] vsync_debounce       = 12'd0;
    reg        clean_cam_vsync      = 1'b0;
    reg        prev_clean_cam_vsync = 1'b0;
    reg        prev_vga_vsync       = 1'b1;
    reg        cam_sync_pending     = 1'b0;
    reg        vga_sync_pending     = 1'b0;

    localparam STATE_BOOT      = 3'd0;
    localparam STATE_IDLE      = 3'd1;
    localparam STATE_WRITE     = 3'd2;
    localparam STATE_WRITE_ACK = 3'd3;
    localparam STATE_READ      = 3'd4;
    localparam STATE_READ_WAIT = 3'd5;

    reg [2:0] state = STATE_BOOT;

    assign avl_address   = avl_write ? write_address : read_address;
    assign avl_writedata = wr_fifo_q;

    always @(posedge clk or posedge reset) begin
        if (reset) begin
            state                <= STATE_BOOT;
            avl_read             <= 1'b0;
            avl_write            <= 1'b0;
            wr_fifo_rdreq        <= 1'b0;
            rd_fifo_wrreq        <= 1'b0;
            rd_fifo_data         <= 16'd0;
            rd_fifo_sclr         <= 1'b0;
            write_address        <= 26'd0;
            read_address         <= 26'd0;
            burst_count          <= 10'd0;
            pending_reads        <= 10'd0;
            boot_delay           <= 16'd0;
            vsync_debounce       <= 12'd0;
            clean_cam_vsync      <= 1'b0;
            prev_clean_cam_vsync <= 1'b0;
            prev_vga_vsync       <= 1'b1;
            cam_sync_pending     <= 1'b0;
            vga_sync_pending     <= 1'b0;
        end else begin
            // Single-cycle pulse defaults
            wr_fifo_rdreq <= 1'b0;
            rd_fifo_wrreq <= 1'b0;
            rd_fifo_sclr  <= 1'b0;

            // Capture incoming SDRAM read data
            if (avl_readdatavalid) begin
                rd_fifo_data  <= avl_readdata;
                rd_fifo_wrreq <= 1'b1;
            end

            // Track in-flight SDRAM reads
            case ({ (avl_read && !avl_waitrequest), avl_readdatavalid })
                2'b10:   pending_reads <= pending_reads + 10'd1;
                2'b01:   if (pending_reads > 10'd0) pending_reads <= pending_reads - 10'd1;
                default: pending_reads <= pending_reads;
            endcase

            // Debounce camera VSYNC and latch edges (never mutate addresses mid-burst)
            if (cam_vsync == 1'b1) begin
                if (vsync_debounce < 12'd2000) vsync_debounce <= vsync_debounce + 12'd1;
                else clean_cam_vsync <= 1'b1;
            end else begin
                vsync_debounce  <= 12'd0;
                clean_cam_vsync <= 1'b0;
            end

            prev_clean_cam_vsync <= clean_cam_vsync;
            prev_vga_vsync       <= vga_vsync;

            if (clean_cam_vsync == 1'b1 && prev_clean_cam_vsync == 1'b0) begin
                cam_sync_pending <= 1'b1;
            end

            if (vga_vsync == 1'b0 && prev_vga_vsync == 1'b1) begin
                vga_sync_pending <= 1'b1;
            end

            // Main Avalon-MM Master FSM
            case (state)
                STATE_BOOT: begin
                    // 1 ms startup margin at 50 MHz for SDRAM initialization
                    if (boot_delay == 16'd50000) state <= STATE_IDLE;
                    else boot_delay <= boot_delay + 16'd1;
                end

                STATE_IDLE: begin
                    // Priority 1: Re-anchor VGA read pointer & flush VGA FIFO during blanking
                    if (vga_sync_pending) begin
                        read_address     <= 26'd0;
                        rd_fifo_sclr     <= 1'b1;
                        vga_sync_pending <= 1'b0;
                    end
                    // Priority 2: Drain any stale tail pixels from camera FIFO during VSYNC
                    else if (cam_sync_pending) begin
                        if (clean_cam_vsync && !wr_fifo_empty) begin
                            wr_fifo_rdreq <= 1'b1;
                        end else begin
                            write_address    <= 26'd0;
                            cam_sync_pending <= 1'b0;
                        end
                    end
                    // Priority 3: Keep VGA FIFO fed (max 255 + 256 = 511 < 1024 depth)
                    else if (rd_fifo_usedw < 10'd256) begin
                        burst_count <= 10'd256;
                        avl_read    <= 1'b1;
                        state       <= STATE_READ;
                    end
                    // Priority 4: Write camera burst to SDRAM
                    else if (wr_fifo_usedw >= 10'd128) begin
                        burst_count <= 10'd128;
                        avl_write   <= 1'b1;
                        state       <= STATE_WRITE;
                    end
                end

                STATE_WRITE: begin
                    // Strictly Avalon-compliant: hold avl_write, address, and data until !waitrequest
                    if (avl_waitrequest == 1'b0) begin
                        avl_write     <= 1'b0;
                        wr_fifo_rdreq <= 1'b1;

                        if (write_address == 26'd614398) write_address <= 26'd0;
                        else write_address <= write_address + 26'd2;

                        if (burst_count == 10'd1) begin
                            state <= STATE_IDLE;
                        end else begin
                            burst_count <= burst_count - 10'd1;
                            state       <= STATE_WRITE_ACK;
                        end
                    end
                end

                STATE_WRITE_ACK: begin
                    // 1-cycle settle so show-ahead camera_fifo presents the next word
                    avl_write <= 1'b1;
                    state     <= STATE_WRITE;
                end

                STATE_READ: begin
                    // Strictly Avalon-compliant: hold avl_read and address until !waitrequest
                    if (avl_waitrequest == 1'b0) begin
                        if (read_address == 26'd614398) read_address <= 26'd0;
                        else read_address <= read_address + 26'd2;

                        if (burst_count == 10'd1) begin
                            avl_read <= 1'b0;
                            state    <= STATE_READ_WAIT;
                        end else begin
                            burst_count <= burst_count - 10'd1;
                        end
                    end
                end

                STATE_READ_WAIT: begin
                    // Wait for all in-flight SDRAM reads to drain before returning to IDLE
                    if (pending_reads == 10'd0) begin
                        state <= STATE_IDLE;
                    end
                end

                default: state <= STATE_BOOT;
            endcase
        end
    end

    // Diagnostic Deadlock Detector (passive only — never cancels Avalon transactions)
    reg [19:0] deadlock_timer = 20'd0;

    always @(posedge clk or posedge reset) begin
        if (reset) begin
            deadlock_timer <= 20'd0;
            bus_frozen     <= 1'b0;
        end else begin
            if ((avl_read || avl_write) && avl_waitrequest == 1'b1) begin
                if (deadlock_timer < 20'd1_000_000)
                    deadlock_timer <= deadlock_timer + 20'd1;
                else
                    bus_frozen <= 1'b1;
            end else begin
                deadlock_timer <= 20'd0;
            end
        end
    end
endmodule