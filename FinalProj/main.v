module main (
	// Hi Professor! (if you're reading this)
	
    input  wire        MAX10_CLK1_50, // Physical Pin P11 (50MHz Oscillator)
    input  wire        KEY0,          // Physical Pin B8 (Active-Low Reset)
    inout  wire [15:0] ARDUINO_IO,    // Arduino Interface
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
    // 1. Core Signals & Resets
    // ==========================================
    wire reset = !KEY0; // Invert active-low button to active-high reset
    wire pll_locked;
    
    // Camera I/O Mapping
    wire [7:0] IMAGE = ARDUINO_IO[7:0];
    wire xclk;
    assign ARDUINO_IO[10] = xclk; 
    wire pclk  = ARDUINO_IO[11];
    wire vsync = ARDUINO_IO[12];
    wire href  = ARDUINO_IO[13];
    wire ready = ARDUINO_IO[14];

    // ==========================================
    // 2. Clock Generation (PLL)
    // ==========================================
    wire sdram_clk;
    assign DRAM_CLK = sdram_clk; // Route phase-shifted clock physically to the RAM chip

    sample_pll pll_inst (
        .inclk0 (MAX10_CLK1_50),
        .areset (reset),        
        .c0     (xclk),         // 24.0 MHz to Camera
        .c1     (sdram_clk),    // 50.0 MHz (-3ns phase shift) to SDRAM
        .locked (pll_locked)    
    );

    // ==========================================
    // 3. Stage 1: Camera Capture (The Writer)
    // ==========================================
    wire        cap_we;
    wire [15:0] cap_pixel;
    wire [9:0]  cap_x; // Unused at top level, but kept for future processing
    wire [8:0]  cap_y; // Unused at top level, but kept for future processing

    ov7670_capture capture_inst (
        .pclk       (pclk),
        .vsync      (vsync),
        .href       (href),
        .d          (IMAGE),
        .we         (cap_we),
        .pixel_data (cap_pixel),
        .x_pos      (cap_x),
        .y_pos      (cap_y)
    );

    // ==========================================
    // 4. Stage 2: Camera Write FIFO (The Shock Absorber)
    // ==========================================
    wire [15:0] cam_fifo_data_out;
    wire        cam_fifo_rdreq;
    wire [9:0]  cam_fifo_usedw;
    wire        cam_fifo_empty;

    camera_fifo cam_fifo_inst (
        .data       (cap_pixel),
        .wrreq      (cap_we && ready), // Only write to FIFO if Arduino says camera is configured
        .wrclk      (pclk),            // Camera clock domain
        
        .q          (cam_fifo_data_out),
        .rdreq      (cam_fifo_rdreq),
        .rdclk      (MAX10_CLK1_50),   // System clock domain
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

    wire mem_frozen;

    sdram_master master_fsm (
        .clk               (MAX10_CLK1_50),
        .reset             (reset),
        
        .bus_frozen        (mem_frozen), // Catch the flag
        
        .cam_vsync         (vsync),  // Wire the Camera sync
        .vga_vsync         (VGA_VS), // Wire the VGA Monitor sync
        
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
        .wr_fifo_q         (cam_fifo_data_out),
        .wr_fifo_rdreq     (cam_fifo_rdreq),
        
        // Connect to VGA FIFO
        .rd_fifo_usedw     (rd_fifo_usedw),
        .rd_fifo_wrreq     (rd_fifo_wrreq),
        .rd_fifo_data      (rd_fifo_data_in)
    );

    sdram_system qsys_sdram (
        .clk_clk                 (MAX10_CLK1_50),
        .reset_reset_n           (!reset), // Qsys uses active-low reset by default
        
        // Avalon Slave Port (Hooked to Master FSM)
        .sdram_slave_address     (avl_address),
        .sdram_slave_byteenable_n(2'b00), // Enable both bytes always
        .sdram_slave_chipselect  (1'b1),
        .sdram_slave_writedata   (avl_writedata),
        .sdram_slave_read_n      (!avl_read),
        .sdram_slave_write_n     (!avl_write),
        .sdram_slave_readdata    (avl_readdata),
        .sdram_slave_readdatavalid(avl_readdatavalid),
        .sdram_slave_waitrequest (avl_waitrequest),
        
        // Physical SDRAM Pins (Exported to the board)
        .sdram_wire_addr         (DRAM_ADDR),
        .sdram_wire_ba           (DRAM_BA),
        .sdram_wire_cas_n        (DRAM_CAS_N),
        .sdram_wire_cke          (DRAM_CKE),
        .sdram_wire_cs_n         (DRAM_CS_N),
        .sdram_wire_dq           (DRAM_DQ),
        .sdram_wire_dqm          ({DRAM_UDQM, DRAM_LDQM}),
        .sdram_wire_ras_n        (DRAM_RAS_N),
        .sdram_wire_we_n         (DRAM_WE_N)
    );

    // ==========================================
    // 6. Stage 4: VGA Read FIFO
    // ==========================================
    wire [15:0] vga_fifo_data_out;
    wire        vga_fifo_rdreq;
    wire        vga_fifo_empty;

    vga_fifo vga_fifo_inst (
        .clock      (MAX10_CLK1_50),
        .data       (rd_fifo_data_in),
        .wrreq      (rd_fifo_wrreq), // Master FSM pushes data in
        .rdreq      (vga_fifo_rdreq), // VGA logic pulls data out
        .empty      (vga_fifo_empty),
        .usedw      (rd_fifo_usedw),
        .q          (vga_fifo_data_out)
    );

    // ==========================================
    // 7. Stage 5: VGA Output (The Reader)
    // ==========================================
    vga_test vga_inst (
        .clk_50     (MAX10_CLK1_50),
        .reset      (reset),
        
        .fifo_data  (vga_fifo_data_out),
        .fifo_empty (vga_fifo_empty),
        .fifo_rdreq (vga_fifo_rdreq),
        
        .VGA_HS     (VGA_HS),
        .VGA_VS     (VGA_VS),
        .VGA_R      (VGA_R),
        .VGA_G      (VGA_G),
        .VGA_B      (VGA_B)
    );

    // Debug LEDs
    assign LEDR[0] = pll_locked;
    assign LEDR[1] = ready;
    assign LEDR[2] = vga_fifo_empty; 
    assign LEDR[3] = mem_frozen;     // LED3 will ignite if Qsys dies!
    assign LEDR[9:4] = 6'b0;    // turned off because it's annoying to have them in their dim state

endmodule