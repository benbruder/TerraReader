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
    input  wire        wr_fifo_empty,
    input  wire [15:0] wr_fifo_q,
    output wire        wr_fifo_rdreq,

    // VGA Read FIFO Interface
    input  wire [9:0]  rd_fifo_usedw,
    output reg         rd_fifo_wrreq,
    output reg  [15:0] rd_fifo_data,
    output reg         rd_fifo_sclr,
	 
	 input  wire        freeze,
	 output wire        frozen_ready
);

    localparam [19:0] FRAME_MAX_OFFSET = 20'd614398; // 640 * 480 * 2 - 2

    // 20-bit intra-frame offsets + 2-bit triple-buffer bank indices (1 MB stride)
    reg [19:0] write_offset    = 20'd0;
    reg [19:0] read_offset     = 20'd0;
    reg [1:0]  write_buf       = 2'd0;
    reg [1:0]  ready_buf       = 2'd1;
    reg [1:0]  read_buf        = 2'd2;
    reg        new_frame_ready = 1'b0;

    reg [9:0]  burst_count     = 10'd0;
    reg [9:0]  pending_reads   = 10'd0;
    reg [15:0] boot_delay      = 16'd0;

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
    localparam STATE_READ      = 3'd3;
    localparam STATE_READ_WAIT = 3'd4;

    reg [2:0] state = STATE_BOOT;

    // Buffer base addresses: Buf0 = 0x000000, Buf1 = 0x100000, Buf2 = 0x200000
    wire [25:0] full_write_addr = {4'd0, write_buf, write_offset};
    wire [25:0] full_read_addr  = {4'd0, read_buf,  read_offset};

    assign avl_address   = avl_write ? full_write_addr : full_read_addr;
    assign avl_writedata = wr_fifo_q;

    // Combinational Show-Ahead FIFO pop: back-to-back writes + VSYNC tail drain
    wire cam_drain_rdreq = (state == STATE_IDLE) && !vga_sync_pending &&
                           cam_sync_pending && clean_cam_vsync && !wr_fifo_empty;

    assign wr_fifo_rdreq = ((state == STATE_WRITE) && avl_write && !avl_waitrequest) ||
                           cam_drain_rdreq;
	 
	// Synchronize mechanical switch SW[0] into the 50 MHz SDRAM domain
    reg [1:0] freeze_sync;
    always @(posedge clk or posedge reset) begin
        if (reset) freeze_sync <= 2'b00;
        else       freeze_sync <= {freeze_sync[0], freeze};
    end

    wire frozen_at_buf0 = freeze_sync[1] && (read_buf == 2'd0);
    assign frozen_ready = frozen_at_buf0;

    always @(posedge clk or posedge reset) begin
        if (reset) begin
            state                <= STATE_BOOT;
            avl_read             <= 1'b0;
            avl_write            <= 1'b0;
            rd_fifo_wrreq        <= 1'b0;
            rd_fifo_data         <= 16'd0;
            rd_fifo_sclr         <= 1'b0;
            write_offset         <= 20'd0;
            read_offset          <= 20'd0;
            write_buf            <= 2'd0;
            ready_buf            <= 2'd1;
            read_buf             <= 2'd2;
            new_frame_ready      <= 1'b0;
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

            // Debounce camera VSYNC and latch edges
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
                // Priority 1: VGA VSYNC — keep reading Buffer 0, block swaps once frozen
                if (vga_sync_pending) begin
                    read_offset      <= 20'd0;
                    rd_fifo_sclr     <= 1'b1;
                    vga_sync_pending <= 1'b0;
                    if (new_frame_ready && !frozen_at_buf0) begin
                        read_buf        <= ready_buf;
                        ready_buf       <= read_buf;
                        new_frame_ready <= 1'b0;
                    end
                end
                // Priority 2: Camera VSYNC — drop pending swaps while frozen
                else if (cam_sync_pending) begin
                    if (frozen_at_buf0) begin
                        cam_sync_pending <= 1'b0;
                    end else if (!(clean_cam_vsync && !wr_fifo_empty)) begin
                        write_offset     <= 20'd0;
                        write_buf        <= ready_buf;
                        ready_buf        <= write_buf;
                        new_frame_ready  <= 1'b1;
                        cam_sync_pending <= 1'b0;
                    end
                end
                // Priority 3: VGA Read Burst — stays live so monitor displays frozen Buffer 0
                else if (rd_fifo_usedw < 10'd256) begin
                    burst_count <= 10'd256;
                    avl_read    <= 1'b1;
                    state       <= STATE_READ;
                end
                // Priority 4: Camera Write Burst — paused while frozen
                else if (!frozen_at_buf0 && wr_fifo_usedw >= 10'd128) begin
                    burst_count <= 10'd128;
                    avl_write   <= 1'b1;
                    state       <= STATE_WRITE;
                end
            end

                STATE_WRITE: begin
                    if (avl_waitrequest == 1'b0) begin
                        if (write_offset == FRAME_MAX_OFFSET) write_offset <= 20'd0;
                        else write_offset <= write_offset + 20'd2;

                        if (burst_count == 10'd1) begin
                            avl_write <= 1'b0;
                            state     <= STATE_IDLE;
                        end else begin
                            burst_count <= burst_count - 10'd1;
                        end
                    end
                end

                STATE_READ: begin
                    if (avl_waitrequest == 1'b0) begin
                        if (read_offset == FRAME_MAX_OFFSET) read_offset <= 20'd0;
                        else read_offset <= read_offset + 20'd2;

                        if (burst_count == 10'd1) begin
                            avl_read <= 1'b0;
                            state    <= STATE_READ_WAIT;
                        end else begin
                            burst_count <= burst_count - 10'd1;
                        end
                    end
                end

                STATE_READ_WAIT: begin
                    if (pending_reads == 10'd0) begin
                        state <= STATE_IDLE;
                    end
                end

                default: state <= STATE_BOOT;
            endcase
        end
    end

    // Diagnostic Deadlock Detector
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