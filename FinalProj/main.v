module main (
	// Hi Professor! (if you're reading this)
	
    input  wire        MAX10_CLK1_50, // Physical Pin P11 (50MHz Oscillator)
    input  wire        KEY0,          // Physical Pin B8 (Active-Low Reset)
    input  wire        SW0,          // Physical Pin C10 (Freeze Memory Bus and Caputure)
    inout  wire [15:0] ARDUINO_IO,    // Arduino Interface
    inout  wire [15:0] GPIO,           // GPIO Interface
    output wire [9:0]  LEDR,          // Debug LEDs
    
    // Physical VGA Output Pins
    output wire [3:0]  VGA_R,
    output wire [3:0]  VGA_G,
    output wire [3:0]  VGA_B,
    output wire        VGA_HS,
    output wire        VGA_VS,

    // Physical SDRAM Output Pins
    output wire [12:0] DRAM_ADDR,
    output wire [1:0]  DRAM_BA,
    output wire        DRAM_CAS_N,
    output wire        DRAM_CKE,
    output wire        DRAM_CLK,
    output wire        DRAM_CS_N,
    inout  wire [15:0] DRAM_DQ,
    output wire        DRAM_LDQM,
    output wire        DRAM_RAS_N,
    output wire        DRAM_UDQM,
    output wire        DRAM_WE_N
);

    // ==========================================
    // 1. Core Signals & Synchronized Reset Bridge
    // ==========================================
    wire pll_locked;
    wire async_reset_n = KEY0 && pll_locked; // Active-low: assert on KEY0 or PLL unlock

    reg [1:0] reset_sync = 2'b00;
    always @(posedge MAX10_CLK1_50 or negedge async_reset_n) begin
        if (!async_reset_n)
            reset_sync <= 2'b00;
        else
            reset_sync <= {reset_sync[0], 1'b1};
    end
    wire sys_reset = !reset_sync[1]; // Active-high, synchronous release in 50 MHz domain

    // Camera I/O Mapping
    wire [7:0] IMAGE = ARDUINO_IO[7:0];
    wire xclk;
    assign ARDUINO_IO[10] = xclk;
    wire pclk  = ARDUINO_IO[11];
    wire vsync = ARDUINO_IO[12];
    wire href  = ARDUINO_IO[13];
    wire ready = ARDUINO_IO[14];

    // 2-FF Synchronizer for camera VSYNC into 50 MHz domain
    reg [1:0] vsync_sync = 2'b00;
    always @(posedge MAX10_CLK1_50) begin
        vsync_sync <= {vsync_sync[0], vsync};
    end
    wire cam_vsync_50m = vsync_sync[1];

    // ==========================================
    // 2. Clock Generation (PLL)
    // ==========================================
    wire sdram_clk;
    assign DRAM_CLK = sdram_clk;

    sample_pll pll_inst (
        .inclk0 (MAX10_CLK1_50),
        .areset (1'b0),         // Keep xclk & DRAM_CLK alive during KEY0 resets
        .c0     (xclk),         // 24.0 MHz to Camera
        .c1     (sdram_clk),    // 50.0 MHz (-3ns phase shift) to SDRAM
        .locked (pll_locked)
    );

    // ==========================================
    // 3. Stage 1: Camera Capture
    // ==========================================
    wire        cap_we;
    wire [15:0] cap_pixel;
    wire [9:0]  cap_x;
    wire [8:0]  cap_y;
    wire        cam_fifo_full;

    ov7670_capture capture_inst (
        .pclk       (pclk),
        .ready      (ready),
        .vsync      (vsync),
        .href       (href),
        .d          (IMAGE),
        .fifo_full  (cam_fifo_full),
        .we         (cap_we),
        .pixel_data (cap_pixel),
        .x_pos      (cap_x),
        .y_pos      (cap_y)
    );

    // ==========================================
    // 4. Stage 2: Camera Write FIFO
    // ==========================================
    wire [15:0] cam_fifo_data_out;
    wire        cam_fifo_rdreq;
    wire [9:0]  cam_fifo_usedw;
    wire        cam_fifo_empty;

    camera_fifo cam_fifo_inst (
        .aclr       (sys_reset),       // Enable 'aclr' in IP Catalog first!
        .data       (cap_pixel),
        .wrreq      (cap_we),
        .wrclk      (pclk),
        .wrfull     (cam_fifo_full),

        .q          (cam_fifo_data_out),
        .rdreq      (cam_fifo_rdreq),
        .rdclk      (MAX10_CLK1_50),
        .rdempty    (cam_fifo_empty),
        .rdusedw    (cam_fifo_usedw)
    );

    // ==========================================
    // 5. Stage 3: SDRAM Master FSM & Qsys (The Brain)
    // ==========================================
    // Avalon Interconnect Wires
    wire        avl_waitrequest;
    wire [15:0] avl_readdata;
    wire        avl_readdatavalid;
    wire [25:0] avl_address;
    wire        avl_read;
    wire        avl_write;
    wire [15:0] avl_writedata;

    // Read FIFO Push Wires
    wire        rd_fifo_wrreq;
    wire [15:0] rd_fifo_data_in;
    wire [9:0]  rd_fifo_usedw;
    wire        rd_fifo_sclr;

    wire mem_frozen;
    wire frozen_ready;
    wire jtag_freeze;

    sdram_master master_fsm (
        .clk               (MAX10_CLK1_50),
        .reset             (sys_reset),

        .bus_frozen        (mem_frozen),

        .cam_vsync         (cam_vsync_50m),
        .vga_vsync         (VGA_VS),

        // Connect to Qsys
        .avl_waitrequest   (avl_waitrequest),
        .avl_readdata      (avl_readdata),
        .avl_readdatavalid (avl_readdatavalid),
        .avl_address       (avl_address),
        .avl_read          (avl_read),
        .avl_write         (avl_write),
        .avl_writedata     (avl_writedata),

        // Connect to Camera FIFO
        .wr_fifo_usedw     (cam_fifo_usedw),
        .wr_fifo_empty     (cam_fifo_empty),
        .wr_fifo_q         (cam_fifo_data_out),
        .wr_fifo_rdreq     (cam_fifo_rdreq),

        // Connect to VGA FIFO
        .rd_fifo_usedw     (rd_fifo_usedw),
        .rd_fifo_wrreq     (rd_fifo_wrreq),
        .rd_fifo_data      (rd_fifo_data_in),
        .rd_fifo_sclr      (rd_fifo_sclr),

        .freeze            (SW0 || jtag_freeze),
        .frozen_ready      (frozen_ready)
    );

    sdram_system qsys_sdram (
        .clk_clk                 (MAX10_CLK1_50),
        .reset_reset_n           (!sys_reset),

        // Avalon-MM Pipeline Bridge s0 (Active-High!)
        .sdram_slave_waitrequest  (avl_waitrequest),
        .sdram_slave_readdata     (avl_readdata),
        .sdram_slave_readdatavalid(avl_readdatavalid),
        .sdram_slave_burstcount   (1'b1),
        .sdram_slave_writedata    (avl_writedata),
        .sdram_slave_address      (avl_address),
        .sdram_slave_write        (avl_write),
        .sdram_slave_read         (avl_read),
        .sdram_slave_byteenable   (2'b11),
        .sdram_slave_debugaccess  (1'b0),

        // Physical SDRAM Pins
        .sdram_wire_addr         (DRAM_ADDR),
        .sdram_wire_ba           (DRAM_BA),
        .sdram_wire_cas_n        (DRAM_CAS_N),
        .sdram_wire_cke          (DRAM_CKE),
        .sdram_wire_cs_n         (DRAM_CS_N),
        .sdram_wire_dq           (DRAM_DQ),
        .sdram_wire_dqm          ({DRAM_UDQM, DRAM_LDQM}),
        .sdram_wire_ras_n        (DRAM_RAS_N),
        .sdram_wire_we_n         (DRAM_WE_N),

        .pio_freeze_export (jtag_freeze),
        .pio_frozen_export (frozen_ready),
    );

    // ==========================================
    // 6. Stage 4: VGA Read FIFO
    // ==========================================
    wire [15:0] vga_fifo_data_out;
    wire        vga_fifo_rdreq;
    wire        vga_fifo_empty;

    vga_fifo vga_fifo_inst (
        .clock      (MAX10_CLK1_50),
        .sclr       (sys_reset || rd_fifo_sclr),
        .data       (rd_fifo_data_in),
        .wrreq      (rd_fifo_wrreq),
        .rdreq      (vga_fifo_rdreq),
        .empty      (vga_fifo_empty),
        .usedw      (rd_fifo_usedw),
        .q          (vga_fifo_data_out)
    );

    // ==========================================
    // 7. Stage 5: VGA Output (The Reader)
    // ==========================================
    vga_test vga_inst (
        .clk_50     (MAX10_CLK1_50),
        .reset      (sys_reset),

        .fifo_data  (vga_fifo_data_out),
        .fifo_empty (vga_fifo_empty),
        .fifo_rdreq (vga_fifo_rdreq),

        .VGA_HS     (VGA_HS),
        .VGA_VS     (VGA_VS),
        .VGA_R      (VGA_R),
        .VGA_G      (VGA_G),
        .VGA_B      (VGA_B)
    );

    // SPI stuff bc I'm cool like that

    wire        crop_wr_en, crop_done, crop_buf_rdy;
    wire [12:0] crop_wr_addr;
    wire [15:0] crop_wr_data;

    center_crop_tap u_crop_tap (
		  .pix_clk             (pclk),
		  .rst                 (sys_reset),
		  .pix_x               (cap_x),
		  .pix_y               ({1'b0, cap_y}),
		  .pix_valid           (cap_we),
		  .pix_rgb565          (cap_pixel),
		  .buf_ready_for_write (crop_buf_rdy),
		  .wr_en               (crop_wr_en),
		  .wr_addr             (crop_wr_addr),
		  .wr_data             (crop_wr_data),
		  .crop_done           (crop_done)
	 );

	 plate_spi_bridge u_spi_bridge (
		  .wr_clk              (pclk),
		  .wr_rst              (sys_reset),
		  .wr_en               (crop_wr_en),
		  .wr_addr             (crop_wr_addr),
		  .wr_data             (crop_wr_data),
		  .crop_done           (crop_done),
		  .buf_ready_for_write (crop_buf_rdy),
		  .meta_det_logit      (16'sd2048),      // +1.0 in Q4.11 (test placeholder)
		  .meta_flags          (16'h0001),       // bit 0 = valid
		  .meta_tl_x           (16'd256), .meta_tl_y (16'd208),
		  .meta_tr_x           (16'd383), .meta_tr_y (16'd208),
		  .meta_br_x           (16'd383), .meta_br_y (16'd271),
		  .meta_bl_x           (16'd256), .meta_bl_y (16'd271),
		  .sys_clk             (MAX10_CLK1_50),
		  .sys_rst             (sys_reset),
		  .spi_sclk            (GPIO[13]),
		  .spi_cs_n            (GPIO[10]),
		  .spi_miso            (GPIO[12]),
		  .frame_ready         (GPIO[9])
	 );

    // Debug LEDs
    assign LEDR[0]   = pll_locked;
    assign LEDR[1]   = ready;
    assign LEDR[2]   = vga_fifo_empty;
    assign LEDR[3]   = mem_frozen;
    assign LEDR[4]   = cam_fifo_full;
    assign LEDR[5]   = frozen_ready;
	 assign LEDR[9] = crop_buf_rdy;   // Should be ON (1) if CS_N is idle high
	 assign LEDR[8] = GPIO[9];        // Turns ON once center_crop_tap fires crop_done
    assign LEDR[7:6] = 2'b0;

endmodule