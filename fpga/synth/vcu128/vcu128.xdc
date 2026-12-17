# lbm_vcu128_top on the VCU128 (xcvu37p-fsvh2892-2L-e), both memory
# back-ends. Pins from the board file xilinx.com:vcu128:part0:1.0.

# --- configuration (SPI x8 flash, 1.8 V bank 0)
set_property CONFIG_VOLTAGE 1.8 [current_design]
set_property CONFIG_MODE SPIx8 [current_design]
set_property BITSTREAM.CONFIG.SPI_BUSWIDTH 8 [current_design]
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
set_property BITSTREAM.CONFIG.UNUSEDPIN Pulldown [current_design]

# --- HBM_REF_CLK_0, 100 MHz: the HBM's reference (MEM = hbm), or the
# source of the design clock's MMCM (MEM = ddr; default_100mhz_clk then
# belongs to the DDR4 IP). Clocks and memory status of each back-end in
# vcu128_hbm.xdc / vcu128_ddr4.xdc.
set_property PACKAGE_PIN F35 [get_ports hbm_refclk_p]
set_property PACKAGE_PIN F36 [get_ports hbm_refclk_n]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {hbm_refclk_p hbm_refclk_n}]
create_clock -name hbm_refclk -period 10.000 [get_ports hbm_refclk_p]

# --- CPU_RESET (SW4), active high
set_property PACKAGE_PIN BM29 [get_ports cpu_reset]
set_property IOSTANDARD LVCMOS12 [get_ports cpu_reset]
set_false_path -from [get_ports cpu_reset]

# --- USB_UART0: TxD of the FPGA on BN26, RxD on BP26. The board file says
# this UART goes to the CP2105; on the board it is channel B of the FT4232
# (/dev/serial/by-id/usb-Xilinx_VCU128_*-if01-port0).
set_property PACKAGE_PIN BN26 [get_ports uart_txd]
set_property PACKAGE_PIN BP26 [get_ports uart_rxd]
set_property IOSTANDARD LVCMOS18 [get_ports {uart_txd uart_rxd}]
set_false_path -from [get_ports uart_rxd]
set_false_path -to   [get_ports uart_txd]

# --- IIC0_MAIN and IIC1_MAIN (board file iic_0 / iic_1), bank 67 at 1.8 V:
# the board's I2C, shared with the system controller (board power)
set_property PACKAGE_PIN BM27 [get_ports {iic_scl[0]}]
set_property PACKAGE_PIN BL28 [get_ports {iic_sda[0]}]
set_property PACKAGE_PIN BL25 [get_ports {iic_scl[1]}]
set_property PACKAGE_PIN BK26 [get_ports {iic_sda[1]}]
set_property IOSTANDARD LVCMOS18 [get_ports {iic_scl[*] iic_sda[*]}]
set_property DRIVE 8 [get_ports {iic_scl[*] iic_sda[*]}]
set_property SLEW SLOW [get_ports {iic_scl[*] iic_sda[*]}]
# the FPGA side of these buses has no (or a very weak) pull-up on the board:
# released SDA took over 7 us to rise and was read as 0 (measured)
set_property PULLTYPE PULLUP [get_ports {iic_scl[*] iic_sda[*]}]
set_false_path -from [get_ports {iic_scl[*] iic_sda[*]}]
set_false_path -to   [get_ports {iic_scl[*] iic_sda[*]}]

# --- GPIO_LED_0..7
set_property PACKAGE_PIN BH24 [get_ports {led[0]}]
set_property PACKAGE_PIN BG24 [get_ports {led[1]}]
set_property PACKAGE_PIN BG25 [get_ports {led[2]}]
set_property PACKAGE_PIN BF25 [get_ports {led[3]}]
set_property PACKAGE_PIN BF26 [get_ports {led[4]}]
set_property PACKAGE_PIN BF27 [get_ports {led[5]}]
set_property PACKAGE_PIN BG27 [get_ports {led[6]}]
set_property PACKAGE_PIN BG28 [get_ports {led[7]}]
set_property IOSTANDARD LVCMOS18 [get_ports {led[*]}]
set_property DRIVE 8 [get_ports {led[*]}]
set_false_path -to [get_ports {led[*]}]
