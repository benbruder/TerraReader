
module sdram_system (
	clk_clk,
	reset_reset_n,
	sdram_slave_waitrequest,
	sdram_slave_readdata,
	sdram_slave_readdatavalid,
	sdram_slave_burstcount,
	sdram_slave_writedata,
	sdram_slave_address,
	sdram_slave_write,
	sdram_slave_read,
	sdram_slave_byteenable,
	sdram_slave_debugaccess,
	sdram_wire_addr,
	sdram_wire_ba,
	sdram_wire_cas_n,
	sdram_wire_cke,
	sdram_wire_cs_n,
	sdram_wire_dq,
	sdram_wire_dqm,
	sdram_wire_ras_n,
	sdram_wire_we_n,
	pio_freeze_export,
	pio_frozen_export);	

	input		clk_clk;
	input		reset_reset_n;
	output		sdram_slave_waitrequest;
	output	[15:0]	sdram_slave_readdata;
	output		sdram_slave_readdatavalid;
	input	[0:0]	sdram_slave_burstcount;
	input	[15:0]	sdram_slave_writedata;
	input	[25:0]	sdram_slave_address;
	input		sdram_slave_write;
	input		sdram_slave_read;
	input	[1:0]	sdram_slave_byteenable;
	input		sdram_slave_debugaccess;
	output	[12:0]	sdram_wire_addr;
	output	[1:0]	sdram_wire_ba;
	output		sdram_wire_cas_n;
	output		sdram_wire_cke;
	output		sdram_wire_cs_n;
	inout	[15:0]	sdram_wire_dq;
	output	[1:0]	sdram_wire_dqm;
	output		sdram_wire_ras_n;
	output		sdram_wire_we_n;
	output		pio_freeze_export;
	input		pio_frozen_export;
endmodule
