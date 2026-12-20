module sdram_master (
    input  wire        clk,
    input  wire        reset,

    // Frame Sync Anchors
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
	 output reg        bus_frozen, // NEW: Export the deadlock flag

    // Camera Write FIFO Interface
    input  wire [9:0]  wr_fifo_usedw,  
    input  wire [15:0] wr_fifo_q,      
    output reg         wr_fifo_rdreq,  

    // VGA Read FIFO Interface
    input  wire [9:0]  rd_fifo_usedw,  
    output reg         rd_fifo_wrreq,  
    output reg  [15:0] rd_fifo_data    
);

    reg [25:0] write_address = 26'd0;
    reg [25:0] read_address  = 26'd0;
    reg [9:0]  burst_count   = 10'd0;
    reg [9:0]  pending_reads = 10'd0; 
    
    // Hardware Protection Counters
    reg [12:0] boot_delay = 13'd0;
    reg [15:0] watchdog   = 16'd0;
    
    // ==============================================================
    // DIGITAL LOW-PASS FILTER (DEBOUNCER)
    // Filters out electrical noise from the jumper wires
    // ==============================================================
    reg [11:0] vsync_debounce = 12'd0;
    reg clean_cam_vsync       = 1'b0;
    reg prev_clean_cam_vsync  = 1'b0;
    reg prev_vga_vsync        = 1'b1;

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
            write_address        <= 26'd0;
            read_address         <= 26'd0;
            burst_count          <= 10'd0;
            pending_reads        <= 10'd0;
            boot_delay           <= 13'd0;
            watchdog             <= 16'd0;
            vsync_debounce       <= 12'd0;
            clean_cam_vsync      <= 1'b0;
            prev_clean_cam_vsync <= 1'b0;
            prev_vga_vsync       <= 1'b1;
        end else begin
            wr_fifo_rdreq <= 1'b0;
            rd_fifo_wrreq <= 1'b0;

            if (avl_readdatavalid) begin
                rd_fifo_data  <= avl_readdata;
                rd_fifo_wrreq <= 1'b1;
            end
            
            case ({ (avl_read && !avl_waitrequest), avl_readdatavalid })
                2'b10: pending_reads <= pending_reads + 10'd1; 
                2'b01: if (pending_reads > 0) pending_reads <= pending_reads - 10'd1; 
                default: pending_reads <= pending_reads;
            endcase

            case (state)
                STATE_BOOT: begin
                    if (boot_delay == 13'd5000) state <= STATE_IDLE; 
                    else boot_delay <= boot_delay + 13'd1;
                end

                STATE_IDLE: begin
                    watchdog <= 16'd0; 
                    
                    if (rd_fifo_usedw < 256) begin
                        burst_count <= 10'd256;
                        state       <= STATE_READ;
                        avl_read    <= 1'b1; 
                    end 
                    else if (wr_fifo_usedw >= 128) begin
                        burst_count <= 10'd128;
                        state       <= STATE_WRITE;
                        avl_write   <= 1'b1; 
                    end
                end

                STATE_WRITE: begin
                    watchdog <= watchdog + 16'd1;
                    
                    if (watchdog > 16'd5000) begin
                        avl_write <= 1'b0;
                        state     <= STATE_IDLE; 
                    end else if (avl_waitrequest == 1'b0) begin
                        watchdog      <= 16'd0;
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
                    avl_write <= 1'b1; 
                    state     <= STATE_WRITE;
                end

                STATE_READ: begin
                    watchdog <= watchdog + 16'd1;
                    
                    if (watchdog > 16'd5000) begin
                        avl_read      <= 1'b0;
                        pending_reads <= 10'd0;
                        state         <= STATE_IDLE; 
                    end else if (avl_waitrequest == 1'b0) begin
                        watchdog <= 16'd0;
                        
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
                    watchdog <= watchdog + 16'd1;
                    if (pending_reads == 10'd0 || watchdog > 16'd5000) begin
                        if (watchdog > 16'd5000) pending_reads <= 10'd0; 
                        state <= STATE_IDLE;
                    end
                end

                default: state <= STATE_BOOT;
            endcase

            // ==============================================================
            // NOISE-IMMUNE FRAME ANCHORS
            // ==============================================================
            
            // 1. Debounce the physical camera wire
            if (cam_vsync == 1'b1) begin
                if (vsync_debounce < 12'd2000) vsync_debounce <= vsync_debounce + 12'd1;
                else clean_cam_vsync <= 1'b1; // Signal is valid!
            end else begin
                vsync_debounce  <= 12'd0;
                clean_cam_vsync <= 1'b0;
            end

            // 2. Track the previous clean states
            prev_clean_cam_vsync <= clean_cam_vsync;
            prev_vga_vsync       <= vga_vsync;

            // 3. Guarantee exactly ONE pointer reset per frame
            if (clean_cam_vsync == 1'b1 && prev_clean_cam_vsync == 1'b0) begin
                write_address <= 26'd0;
            end
            
            if (vga_vsync == 1'b0 && prev_vga_vsync == 1'b1) begin
                read_address  <= 26'd0;
            end
        end
    end
	 
	 // ==============================================================
    // DEADLOCK DETECTOR
    // ==============================================================
    reg [19:0] deadlock_timer = 20'd0;

    always @(posedge clk or posedge reset) begin
        if (reset) begin
            deadlock_timer <= 20'd0;
            bus_frozen     <= 1'b0;
        end else begin
            // If the FSM is actively requesting the bus, but Qsys says WAIT...
            if ((avl_read || avl_write) && avl_waitrequest == 1'b1) begin
                deadlock_timer <= deadlock_timer + 20'd1;
                
                // If it waits for 1 million cycles (20ms), it's dead.
                if (deadlock_timer > 20'd1_000_000) begin
                    bus_frozen <= 1'b1;
                end
            end else begin
                deadlock_timer <= 20'd0; // Reset timer if bus is moving
            end
        end
    end
endmodule