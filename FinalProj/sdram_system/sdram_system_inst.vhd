	component sdram_system is
		port (
			clk_clk                   : in    std_logic                     := 'X';             -- clk
			reset_reset_n             : in    std_logic                     := 'X';             -- reset_n
			sdram_slave_waitrequest   : out   std_logic;                                        -- waitrequest
			sdram_slave_readdata      : out   std_logic_vector(15 downto 0);                    -- readdata
			sdram_slave_readdatavalid : out   std_logic;                                        -- readdatavalid
			sdram_slave_burstcount    : in    std_logic_vector(0 downto 0)  := (others => 'X'); -- burstcount
			sdram_slave_writedata     : in    std_logic_vector(15 downto 0) := (others => 'X'); -- writedata
			sdram_slave_address       : in    std_logic_vector(25 downto 0) := (others => 'X'); -- address
			sdram_slave_write         : in    std_logic                     := 'X';             -- write
			sdram_slave_read          : in    std_logic                     := 'X';             -- read
			sdram_slave_byteenable    : in    std_logic_vector(1 downto 0)  := (others => 'X'); -- byteenable
			sdram_slave_debugaccess   : in    std_logic                     := 'X';             -- debugaccess
			sdram_wire_addr           : out   std_logic_vector(12 downto 0);                    -- addr
			sdram_wire_ba             : out   std_logic_vector(1 downto 0);                     -- ba
			sdram_wire_cas_n          : out   std_logic;                                        -- cas_n
			sdram_wire_cke            : out   std_logic;                                        -- cke
			sdram_wire_cs_n           : out   std_logic;                                        -- cs_n
			sdram_wire_dq             : inout std_logic_vector(15 downto 0) := (others => 'X'); -- dq
			sdram_wire_dqm            : out   std_logic_vector(1 downto 0);                     -- dqm
			sdram_wire_ras_n          : out   std_logic;                                        -- ras_n
			sdram_wire_we_n           : out   std_logic;                                        -- we_n
			pio_freeze_export         : out   std_logic;                                        -- export
			pio_frozen_export         : in    std_logic                     := 'X'              -- export
		);
	end component sdram_system;

	u0 : component sdram_system
		port map (
			clk_clk                   => CONNECTED_TO_clk_clk,                   --         clk.clk
			reset_reset_n             => CONNECTED_TO_reset_reset_n,             --       reset.reset_n
			sdram_slave_waitrequest   => CONNECTED_TO_sdram_slave_waitrequest,   -- sdram_slave.waitrequest
			sdram_slave_readdata      => CONNECTED_TO_sdram_slave_readdata,      --            .readdata
			sdram_slave_readdatavalid => CONNECTED_TO_sdram_slave_readdatavalid, --            .readdatavalid
			sdram_slave_burstcount    => CONNECTED_TO_sdram_slave_burstcount,    --            .burstcount
			sdram_slave_writedata     => CONNECTED_TO_sdram_slave_writedata,     --            .writedata
			sdram_slave_address       => CONNECTED_TO_sdram_slave_address,       --            .address
			sdram_slave_write         => CONNECTED_TO_sdram_slave_write,         --            .write
			sdram_slave_read          => CONNECTED_TO_sdram_slave_read,          --            .read
			sdram_slave_byteenable    => CONNECTED_TO_sdram_slave_byteenable,    --            .byteenable
			sdram_slave_debugaccess   => CONNECTED_TO_sdram_slave_debugaccess,   --            .debugaccess
			sdram_wire_addr           => CONNECTED_TO_sdram_wire_addr,           --  sdram_wire.addr
			sdram_wire_ba             => CONNECTED_TO_sdram_wire_ba,             --            .ba
			sdram_wire_cas_n          => CONNECTED_TO_sdram_wire_cas_n,          --            .cas_n
			sdram_wire_cke            => CONNECTED_TO_sdram_wire_cke,            --            .cke
			sdram_wire_cs_n           => CONNECTED_TO_sdram_wire_cs_n,           --            .cs_n
			sdram_wire_dq             => CONNECTED_TO_sdram_wire_dq,             --            .dq
			sdram_wire_dqm            => CONNECTED_TO_sdram_wire_dqm,            --            .dqm
			sdram_wire_ras_n          => CONNECTED_TO_sdram_wire_ras_n,          --            .ras_n
			sdram_wire_we_n           => CONNECTED_TO_sdram_wire_we_n,           --            .we_n
			pio_freeze_export         => CONNECTED_TO_pio_freeze_export,         --  pio_freeze.export
			pio_frozen_export         => CONNECTED_TO_pio_frozen_export          --  pio_frozen.export
		);

