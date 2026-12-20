module ov7670_capture (
    input  wire        pclk,       // Pixel Clock from Camera (Arduino_IO11)
    input  wire        vsync,      // Vertical Sync from Camera (Arduino_IO12)
    input  wire        href,       // Horizontal Reference from Camera (Arduino_IO13)
    input  wire  [7:0] d,          // 8-bit Data Bus from Camera (Arduino_IO7 down to IO0)
    
    output reg         we,         // Write Enable: Pulses HIGH when a full pixel is ready
    output reg  [15:0] pixel_data, // The stitched 16-bit RGB565 pixel
    output reg  [9:0]  x_pos,      // Current X coordinate (0 to 639)
    output reg  [8:0]  y_pos       // Current Y coordinate (0 to 479)
);

    reg [7:0] high_byte;
    reg       byte_state; // 0 = Waiting for High Byte, 1 = Waiting for Low Byte

    // The entire module is driven by the camera's clock, not the FPGA's 50MHz clock!
    always @(posedge pclk) begin
        
        // Default state: do not write to memory unless we explicitly say so
        we <= 1'b0;

        if (vsync == 1'b1) begin
            // VSYNC is HIGH: The camera is returning to the top-left of the screen.
            // Reset our coordinates and byte state for the new frame.
            x_pos      <= 0;
            y_pos      <= 0;
            byte_state <= 0;
        end 
        else if (href == 1'b1) begin
            // HREF is HIGH: The camera is actively transmitting a valid row of pixels.
            
            if (byte_state == 1'b0) begin
                // -- BYTE 1: The High Byte (Red and Green) --
                high_byte  <= d;        // Save it to our temporary register
                byte_state <= 1'b1;     // Flip state to look for the next byte
            end 
            else begin
                // -- BYTE 2: The Low Byte (Green and Blue) --
					 pixel_data <= {high_byte, d}; 
					 
                we         <= 1'b1;           // Tell our RAM: "Save this pixel NOW!"
                byte_state <= 1'b0;           // Reset state for the next pixel
                
                // Move one pixel to the right
                if (x_pos < 639) begin
                    x_pos <= x_pos + 1;
                end
            end
        end 
        else begin
            // HREF is LOW: The row is finished (horizontal blanking).
            // Reset X to 0, and move one row down (Y + 1).
            if (x_pos > 0) begin
                x_pos <= 0;
                if (y_pos < 479) begin
                    y_pos <= y_pos + 1;
                end
            end
            
            // Safety measure: Ensure state is reset in case a clock pulse was dropped
            byte_state <= 0; 
        end
    end

endmodule