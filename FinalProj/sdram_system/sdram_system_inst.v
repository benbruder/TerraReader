	sdram_system u0 (
		.clk_clk                   (<connected-to-clk_clk>),                   //         clk.clk
		.reset_reset_n             (<connected-to-reset_reset_n>),             //       reset.reset_n
		.sdram_slave_waitrequest   (<connected-to-sdram_slave_waitrequest>),   // sdram_slave.waitrequest
		.sdram_slave_readdata      (<connected-to-sdram_slave_readdata>),      //            .readdata
		.sdram_slave_readdatavalid (<connected-to-sdram_slave_readdatavalid>), //            .readdatavalid
		.sdram_slave_burstcount    (<connected-to-sdram_slave_burstcount>),    //            .burstcount
		.sdram_slave_writedata     (<connected-to-sdram_slave_writedata>),     //            .writedata
		.sdram_slave_address       (<connected-to-sdram_slave_address>),       //            .address
		.sdram_slave_write         (<connected-to-sdram_slave_write>),         //            .write
		.sdram_slave_read          (<connected-to-sdram_slave_read>),          //            .read
		.sdram_slave_byteenable    (<connected-to-sdram_slave_byteenable>),    //            .byteenable
		.sdram_slave_debugaccess   (<connected-to-sdram_slave_debugaccess>),   //            .debugaccess
		.sdram_wire_addr           (<connected-to-sdram_wire_addr>),           //  sdram_wire.addr
		.sdram_wire_ba             (<connected-to-sdram_wire_ba>),             //            .ba
		.sdram_wire_cas_n          (<connected-to-sdram_wire_cas_n>),          //            .cas_n
		.sdram_wire_cke            (<connected-to-sdram_wire_cke>),            //            .cke
		.sdram_wire_cs_n           (<connected-to-sdram_wire_cs_n>),           //            .cs_n
		.sdram_wire_dq             (<connected-to-sdram_wire_dq>),             //            .dq
		.sdram_wire_dqm            (<connected-to-sdram_wire_dqm>),            //            .dqm
		.sdram_wire_ras_n          (<connected-to-sdram_wire_ras_n>),          //            .ras_n
		.sdram_wire_we_n           (<connected-to-sdram_wire_we_n>),           //            .we_n
		.pio_freeze_export         (<connected-to-pio_freeze_export>),         //  pio_freeze.export
		.pio_frozen_export         (<connected-to-pio_frozen_export>)          //  pio_frozen.export
	);

