module ov7670_capture (
    input  wire        pclk,
    input  wire        ready,      // Asynchronous ready from Arduino/ESP32
    input  wire        vsync,
    input  wire        href,
    input  wire  [7:0] d,
    input  wire        fifo_full,  // Connect to camera_fifo.wrfull
    output reg         we,
    output reg  [15:0] pixel_data,
    output reg  [9:0]  x_pos,
    output reg  [8:0]  y_pos
);

    // 2-FF synchronizer for external 'ready' into pclk domain
    reg ready_meta = 1'b0;
    reg ready_sync = 1'b0;

    // Only change capture enable during VSYNC so we never capture a partial frame
    reg capture_en = 1'b0;

    reg [7:0] high_byte  = 8'd0;
    reg       byte_state = 1'b0;

    always @(posedge pclk) begin
        ready_meta <= ready;
        ready_sync <= ready_meta;

        we <= 1'b0;

        if (vsync == 1'b1) begin
            x_pos      <= 10'd0;
            y_pos      <= 9'd0;
            byte_state <= 1'b0;
            capture_en <= ready_sync;
        end
        else if (href == 1'b1) begin
            if (byte_state == 1'b0) begin
                high_byte  <= d;
                byte_state <= 1'b1;
            end
            else begin
                pixel_data <= {high_byte, d};
                byte_state <= 1'b0;

                if (capture_en && !fifo_full && (x_pos < 10'd640) && (y_pos < 9'd480)) begin
                    we <= 1'b1;
                end
                x_pos <= x_pos + 10'd1;
            end
        end
        else begin
            if (x_pos != 10'd0) begin
                x_pos <= 10'd0;
                y_pos <= y_pos + 9'd1;
            end
            byte_state <= 1'b0;
        end
    end
endmodule