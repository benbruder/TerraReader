# Primary 50 MHz board oscillator
create_clock -name MAX10_CLK1_50 -period 20.000 [get_ports {MAX10_CLK1_50}]

# External OV7670 pixel clock (24 MHz max)
create_clock -name cam_pclk -period 41.667 [get_ports {ARDUINO_IO[11]}]

# Automatically constrain sample_pll outputs (c0 = 24 MHz xclk, c1 = 50 MHz -3ns DRAM_CLK)
derive_pll_clocks
derive_clock_uncertainty

# Declare pclk and the 50 MHz system/PLL clocks as asynchronous (handled by dcfifo & 2-FF syncs)
set_clock_groups -asynchronous \
    -group {MAX10_CLK1_50 pll_inst|altpll_component|auto_generated|pll1|clk[0] pll_inst|altpll_component|auto_generated|pll1|clk[1]} \
    -group {cam_pclk}

# Asynchronous external inputs/outputs (pushbutton, LEDs, Arduino ready)
set_false_path -from [get_ports {KEY0 ARDUINO_IO[14]}]
set_false_path -to   [get_ports {LEDR[*]}]