module main (
	input wire clk, reset, fastclk,
	input wire [9:0] sw,
	output wire [39:0] disp_out,
	output wire [6:0] count_out,
	output wire [9:0] cheat);
	
	reg [7:0] out [0:4];
	assign disp_out[7:0] = out[0];
	assign disp_out[15:8] = out[1];
	assign disp_out[23:16] = out[2];
	assign disp_out[31:24] = out[3];
	assign disp_out[39:32] = out[4];
	
	wire [1:0] guess [0:4];
	assign guess[0] = sw[1:0];
	assign guess[1] = sw[3:2];
	assign guess[2] = sw[5:4];
	assign guess[3] = sw[7:6];
	assign guess[4] = sw[9:8];
	
	wire [9:0] rando;
	wire [1:0] ans [0:4];
	assign ans[0] = rando[1:0];
	assign ans[1] = rando[3:2];
	assign ans[2] = rando[5:4];
	assign ans[3] = rando[7:6];
	assign ans[4] = rando[9:8];
	
	
	parameter NO = 7'b1000000, CLOSE = 7'b0001001, YES = 7'b0110110; //40, 09, 36 hex respectively
	parameter [69:0] numbers = {7'b1101111, // 9
					7'b1111111,
					7'b0000111,
					7'b1111101,
					7'b1101101,
					7'b1100110,
					7'b1001111,
					7'b1011011,  // ^etc.
					7'b0000110,  // 1
					7'b0111111}; // 0
					
	reg c_state, n_state;
	wire rando_ready;
	
	assign count_out = numbers[(c_state*7)+:7];
	assign cheat = rando;
	
	getrng rando_gen(fastclk, reset, rando_ready, rando);
		
	
	always @(posedge clk, posedge reset) begin
		if (reset) begin
			c_state <= 4'd0;
		end else
			c_state <= n_state;
	end
	
	integer i;
	always @(posedge clk) begin // since clk is our input
		if (c_state == 4'd9)
			n_state = 4'd0;
		else if ((c_state == 4'd0) & (~rando_ready))
			n_state = 4'd0;
		else
			n_state = c_state + 1;
		
		for (i = 0; i < 5; i=i+1) begin
			if (guess[i] == ans[i])
				out[i] = YES;
			else if ((guess[i] == ans[0]) | (guess[i] == ans[1]) | (guess[i] == ans[2]) | (guess[i] == ans[3]) | (guess[i] == ans[4]))
				out[i] = CLOSE;
			else
				out[i] = NO;
		end
	end	
				
	
endmodule

