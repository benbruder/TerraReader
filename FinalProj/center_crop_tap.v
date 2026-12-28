// ============================================================================
// center_crop_tap.v
// Taps a 128x64 center window (x=256..383, y=208..271) from the live 640x480
// RGB565 stream to drive plate_spi_bridge during hardware bring-up.
// ============================================================================
module center_crop_tap (
    input  wire        pix_clk,
    input  wire        rst,
    input  wire [9:0]  pix_x,
    input  wire [9:0]  pix_y,
    input  wire        pix_valid,           // video_on / active pixel
    input  wire [15:0] pix_rgb565,
    input  wire        buf_ready_for_write,

    output reg         wr_en,
    output reg  [12:0] wr_addr,
    output reg  [15:0] wr_data,
    output reg         crop_done
);

    reg capturing;
    reg last_pix_d1;

    wire in_box = pix_valid &&
                  (pix_x >= 10'd256) && (pix_x < 10'd384) &&
                  (pix_y >= 10'd208) && (pix_y < 10'd272);

    wire [5:0] rel_y = pix_y - 10'd208;
    wire [6:0] rel_x = pix_x - 10'd256;

    always @(posedge pix_clk or posedge rst) begin
        if (rst) begin
            capturing   <= 1'b0;
            wr_en       <= 1'b0;
            wr_addr     <= 13'd0;
            wr_data     <= 16'd0;
            last_pix_d1 <= 1'b0;
            crop_done   <= 1'b0;
        end else begin
            wr_en       <= 1'b0;
            last_pix_d1 <= 1'b0;
            crop_done   <= last_pix_d1;   // Pulses 1 cycle AFTER pixel 8191 commits

            // Arm anywhere above line 208 so we always capture a full, aligned window
				if (!capturing && buf_ready_for_write && (pix_y < 10'd208)) begin
					 capturing <= 1'b1;
				end else if (capturing && in_box) begin
                wr_en   <= 1'b1;
                wr_addr <= {rel_y, rel_x};
                wr_data <= pix_rgb565;

                if ((pix_x == 10'd383) && (pix_y == 10'd271)) begin
                    capturing   <= 1'b0;
                    last_pix_d1 <= 1'b1;
                end
            end
        end
    end

endmodule