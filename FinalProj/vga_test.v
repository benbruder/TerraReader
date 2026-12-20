module vga_test (
    input  wire        clk_50,     // 50 MHz pixel clock
    input  wire        reset,      // Active-high reset
    
    // ==========================================
    // VGA FIFO Interface (Show-Ahead Mode)
    // ==========================================
    input  wire [15:0] fifo_data,  // 16-bit RGB565 Pixel from SDRAM
    input  wire        fifo_empty, // Is the FIFO out of data?
    output wire        fifo_rdreq, // Acknowledge / Pull next pixel

    // ==========================================
    // Physical VGA Output Pins
    // ==========================================
    output reg         VGA_HS,     // Horizontal Sync
    output reg         VGA_VS,     // Vertical Sync
    output reg  [3:0]  VGA_R,      // 4-bit Red
    output reg  [3:0]  VGA_G,      // 4-bit Green
    output reg  [3:0]  VGA_B       // 4-bit Blue
);

    // Standard 640x480 @ 60Hz VGA Timing Constants
    parameter H_ACTIVE = 640;
    parameter H_FP     = 16;  // Front Porch
    parameter H_SYNC   = 96;  // Sync Pulse
    parameter H_BP     = 48;  // Back Porch
    parameter H_TOTAL  = 800; // Total pixels per line

    parameter V_ACTIVE = 480;
    parameter V_FP     = 10;  // Front Porch
    parameter V_SYNC   = 2;   // Sync Pulse
    parameter V_BP     = 33;  // Back Porch
    parameter V_TOTAL  = 525; // Total lines per frame

    reg [9:0] h_count = 0;
    reg [9:0] v_count = 0;

    // Clock Enable Generation (25 MHz)
    reg clk_25 = 0;
    always @(posedge clk_50) begin
        clk_25 <= ~clk_25;
    end

    // Are we currently inside the visible screen area?
    wire active_video = (h_count < H_ACTIVE) && (v_count < V_ACTIVE);

    // -------------------------------------------------------------------------
    // The Read Request Logic
    // Because clk_25 is HIGH for exactly one 50MHz cycle, this combinatorial
    // wire pulses 'rdreq' to the 50MHz FIFO for exactly one cycle, consuming
    // exactly one pixel per VGA tick, but ONLY when we are actually drawing.
    // -------------------------------------------------------------------------
    assign fifo_rdreq = (active_video && clk_25 && !fifo_empty) ? 1'b1 : 1'b0;

    always @(posedge clk_50 or posedge reset) begin
        if (reset) begin
            h_count <= 0;
            v_count <= 0;
            VGA_HS  <= 1'b1;
            VGA_VS  <= 1'b1;
            VGA_R   <= 4'b0000;
            VGA_G   <= 4'b0000;
            VGA_B   <= 4'b0000;
        end else if (clk_25) begin
            
            // 1. Horizontal & Vertical Counters
            if (h_count == H_TOTAL - 1) begin
                h_count <= 0;
                if (v_count == V_TOTAL - 1) begin
                    v_count <= 0;
                end else begin
                    v_count <= v_count + 1;
                end
            end else begin
                h_count <= h_count + 1;
            end

            // 2. Generate Sync Pulses (Active Low)
            VGA_HS <= ~((h_count >= H_ACTIVE + H_FP) && (h_count < H_ACTIVE + H_FP + H_SYNC));
            VGA_VS <= ~((v_count >= V_ACTIVE + V_FP) && (v_count < V_ACTIVE + V_FP + V_SYNC));

            // 3. Draw the Pixels
            if (active_video) begin
                if (!fifo_empty) begin
                    // Truncate RGB565 to RGB444 by taking the top 4 bits of each channel
                    VGA_R <= fifo_data[15:12]; // Top 4 bits of Red
                    VGA_G <= fifo_data[10:7];  // Top 4 bits of Green
                    VGA_B <= fifo_data[4:1];   // Top 4 bits of Blue
                end else begin
                    // FIFO Starvation Error: Draw bright red if SDRAM isn't keeping up
                    VGA_R <= 4'hF;
                    VGA_G <= 4'h0;
                    VGA_B <= 4'h0;
                end
            end else begin
                // Monitor MUST be driven black during horizontal/vertical blanking
                VGA_R <= 4'h0;
                VGA_G <= 4'h0;
                VGA_B <= 4'h0;
            end
        end
    end

endmodule