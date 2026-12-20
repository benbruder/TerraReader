module ov7670_capture (
    input  wire        pclk,
    input  wire        vsync,
    input  wire        href,
    input  wire  [7:0] d,
    output reg         we,
    output reg  [15:0] pixel_data,
    output reg  [9:0]  x_pos,
    output reg  [8:0]  y_pos
);

    reg [7:0] high_byte;
    reg       byte_state; 

    always @(posedge pclk) begin
        we <= 1'b0; 

        if (vsync == 1'b1) begin
            x_pos      <= 0;
            y_pos      <= 0;
            byte_state <= 0;
        end 
        else if (href == 1'b1) begin
            if (byte_state == 1'b0) begin
                high_byte  <= d;
                byte_state <= 1'b1;
            end 
            else begin
                pixel_data <= {high_byte, d};
                byte_state <= 1'b0;
                
                // Hardware Bounding Box
                if (x_pos < 10'd640 && y_pos < 9'd480) begin
                    we <= 1'b1;
                end
                x_pos <= x_pos + 10'd1;
            end
        end 
        else begin
            // Falling edge of HREF (Row is done)
            if (x_pos > 0) begin
                x_pos <= 0;
                y_pos <= y_pos + 9'd1;
            end
            byte_state <= 1'b0;
        end
    end
endmodule