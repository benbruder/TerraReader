module getrng (
	input wire clk, reset,
	output reg ready,
	output reg [9:0] out
	);
	
	parameter RUN = 1'd0, DONE = 1'd1;
	
	parameter cycles_to_run = 8'd253;
	
	reg osc_enable;
	reg [1:0] state;
	
	wire [9:0] osc_out;
	genvar i;
	generate
		for (i = 0; i < 10; i = i+1) begin : bunch_o_bitz
			oscillator osc_instance (
				.enable(osc_enable),
				.out(osc_out[i])
			);
		end
	endgenerate
	
	reg [7:0] timer;
	
	always @(posedge clk, posedge reset) begin
		if (reset) begin
			timer <= 0;
			osc_enable <= 0;
			state <= RUN;
			ready <= 0;
			out <= 0;
		end else begin
			out <= ~(osc_out+6742069)%1024;
			case (state) // can do this 3-in-1
				RUN: begin
					osc_enable <= 1;
					if (timer >= cycles_to_run)
						state <= DONE;
					else
						timer <= timer + 1;
				end
				DONE: begin
					osc_enable <= 0;
					ready <= 1;
				end
			endcase
		end
	end
endmodule
		

module oscillator (
	input wire enable,
	output wire out );
	
	(* keep = "true" *) wire w1;
	(* keep = "true" *) wire w2;
	(* keep = "true" *) wire w3;
	(* keep = "true" *) wire w4;
	
	// unstable infinite loop circuit for randomness :) might work better on the fpga
	assign w1 = ~(enable & w4);
	assign w2 = ~w1;
	assign w3 = ~w2;
	assign w4 = ~w3;
	
	assign out = w4;
endmodule
