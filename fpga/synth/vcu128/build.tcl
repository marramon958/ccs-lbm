# The LBM accelerator for the VCU128, full implementation and bitstream.
#   vivado -mode batch -source synth/vcu128/build.tcl -tclargs GENDIR NCU MHZ OUT [MAX_NX MAX_NY [PER_SLR [EFFORT [MX [PACK [MEM [REF]]]]]]]
# MX = 1: the cell-block storage of CCS (D2Q9, shifting on; lbm_cu.sv).
# PACK = 1: packed rows (MX = 1) or dense FP32 rows (MX = 0).
# MEM = hbm (default) or ddr: the DDR4 back-end (gen_top.py): the DDR4
# IP and an AXI interconnect instead of the HBM IP.
# EFFORT: default, or explore (more aggressive placement, physical
# optimisation and routing directives; slower).
# GENDIR holds the generator's lbm_dp.sv and lbm_lat_pkg.sv (gen_collide.py),
# run from fpga/. Outputs in OUT: lbm.bit, reports,
# timing_check.txt (MET or VIOLATED with WNS/WHS), routed checkpoint.
set gen    [lindex $argv 0]
set ncu    [lindex $argv 1]
set mhz    [lindex $argv 2]
set out    [lindex $argv 3]
set max_nx [expr {[llength $argv] > 4 ? [lindex $argv 4] : 1024}]
set max_ny [expr {[llength $argv] > 5 ? [lindex $argv 5] : 1024}]
# units per SLR (pblocks): SLR0 holds the HBM controllers and is filled first
set per_slr [expr {[llength $argv] > 6 ? [lindex $argv 6] : 2}]
set effort  [expr {[llength $argv] > 7 ? [lindex $argv 7] : {default}}]
set mx      [expr {[llength $argv] > 8 ? [lindex $argv 8] : 0}]
set pack    [expr {[llength $argv] > 9 ? [lindex $argv 9] : 0}]
set mem     [expr {[llength $argv] > 10 ? [lindex $argv 10] : {hbm}}]
# REF = 1: the tile reference (lbm_ref.sv, lbmx_enc_off.sv; MX = 1, PACK = 1)
set ref     [expr {[llength $argv] > 11 ? [lindex $argv 11] : 0}]
# LBM_MAXBEATS: beats of 32 bytes per burst of each unit. Default 128 (4 KB)
# on DDR4 (one row activation per 512 bytes), 16 (512 bytes) on the HBM.
# The burst series of the paper sets it to 16, 32, 64 and 128.
set maxbeats [expr {[info exists ::env(LBM_MAXBEATS)] ? $::env(LBM_MAXBEATS) : ($mem eq {ddr} ? 128 : 16)}]
set part   xcvu37p-fsvh2892-2L-e
file mkdir $out
set_part $part
set_param general.maxThreads 8

# --- top (gen_top.py prints the number of memory ports: 2*NL*NCU for the
# units and the host's, or shared when that makes 17)
set nports [exec python3 synth/vcu128/gen_top.py $ncu $gen/lbm_lat_pkg.sv $out/lbm_vcu128_top.sv $mx $pack $mem $ref]
puts "memory $mem, ports: $nports"

# --- IP, MEM = ddr: the DDR4 (component interface of the VCU128, set by hand
# rather than from the board preset, which has ECC on and no data mask: here
# 64 data bits, ECC off, data mask on, so a partial 512-bit write needs no
# read-modify-write) and the AXI interconnect, one slave port per unit port
# and the host's (256 bits on the design clock, asynchronous, packet FIFOs so
# that a slow master never holds the crossbar), crossbar and master at 512 bits
# on the DDR4's clock
proc ddr_ips {ipdir nports} {
  create_ip -name ddr4 -vendor xilinx.com -library ip -module_name ddr4_0 -dir $ipdir
  set ip [get_ips ddr4_0]
  # one at a time, in this order (clamshell needs the data width first)
  foreach {k v} {C0.DDR4_MemoryType Components C0.DDR4_MemoryPart MT40A512M16HA-075E
                 C0.DDR4_TimePeriod 750 C0.DDR4_InputClockPeriod 10000 C0.DDR4_Ecc false
                 C0.DDR4_DataWidth 64 C0.DDR4_Clamshell true C0.CS_WIDTH 2 C0.BANK_GROUP_WIDTH 1
                 C0.DDR4_DataMask DM_NO_DBI C0.DDR4_AxiSelection true C0.DDR4_AxiDataWidth 512
                 C0.DDR4_AxiIDWidth 4 C0.DDR4_CasLatency 19 System_Clock Differential
                 Debug_Signal Disable} {
    set_property CONFIG.$k $v $ip
    if {[get_property CONFIG.$k $ip] ne $v} { error "ddr4_0: $k is [get_property CONFIG.$k $ip], not $v" }
  }
  # LBM_DDR_ORDERING=Strict: the controller keeps the order of requests (default Normal: it reorders)
  if {[info exists ::env(LBM_DDR_ORDERING)]} {
    set_property CONFIG.C0.DDR4_Ordering $::env(LBM_DDR_ORDERING) $ip
    puts "ddr4_0: C0.DDR4_Ordering = [get_property CONFIG.C0.DDR4_Ordering $ip]"
  }
  # LBM_DDR_ADDRMAP: the controller's address map (default ROW_COLUMN_BANK: bank
  # and bank group just above each 64-byte access, so a 512-byte burst opens a
  # row in all 8 banks; ROW_BANK_COLUMN keeps 8 KB of a row in one bank)
  if {[info exists ::env(LBM_DDR_ADDRMAP)]} {
    set_property CONFIG.C0.DDR4_Mem_Add_Map $::env(LBM_DDR_ADDRMAP) $ip
  }
  foreach p {C0.DDR4_MemoryPart C0.DDR4_TimePeriod C0.DDR4_DataWidth C0.DDR4_Ecc C0.DDR4_DataMask
             C0.DDR4_AxiDataWidth C0.DDR4_AxiAddressWidth C0.DDR4_Mem_Add_Map C0.DDR4_AxiArbitrationScheme} {
    puts "ddr4_0: $p = [get_property CONFIG.$p $ip]"
  }
  generate_target all $ip
  synth_ip $ip
  create_ip -name axi_interconnect -vendor xilinx.com -library ip -version 1.7 -module_name ic_0 -dir $ipdir
  set ic [get_ips ic_0]
  set d [list CONFIG.NUM_SLAVE_PORTS $nports CONFIG.INTERCONNECT_DATA_WIDTH 512 CONFIG.AXI_ADDR_WIDTH 32 \
              CONFIG.M00_AXI_DATA_WIDTH 512 CONFIG.M00_AXI_IS_ACLK_ASYNC 1 CONFIG.M00_AXI_REGISTER 1 \
              CONFIG.M00_AXI_READ_ISSUING 32 CONFIG.M00_AXI_WRITE_ISSUING 32]
  for {set i 0} {$i < $nports} {incr i} {
    set x [format S%02d_AXI $i]
    lappend d CONFIG.${x}_DATA_WIDTH 256 CONFIG.${x}_IS_ACLK_ASYNC 0 CONFIG.${x}_REGISTER 1 \
              CONFIG.${x}_READ_ACCEPTANCE 16 CONFIG.${x}_WRITE_ACCEPTANCE 16 \
              CONFIG.${x}_READ_FIFO_DEPTH 512 CONFIG.${x}_WRITE_FIFO_DEPTH 512 \
              CONFIG.${x}_READ_FIFO_DELAY 1 CONFIG.${x}_WRITE_FIFO_DELAY 1
  }
  set_property -dict $d $ic
  foreach p {NUM_SLAVE_PORTS INTERCONNECT_DATA_WIDTH S00_AXI_READ_ACCEPTANCE S00_AXI_WRITE_FIFO_DEPTH M00_AXI_READ_ISSUING} {
    puts "ic_0: $p = [get_property CONFIG.$p $ic]"
  }
  generate_target all $ic
  synth_ip $ic
}

set ipdir $out/ip
file delete -force $ipdir
file mkdir $ipdir
if {$mem eq "ddr"} {
  ddr_ips $ipdir $nports
} else {
# --- IP: the HBM (one stack, switch on, AXI clock = design clock)
  create_ip -name hbm -vendor xilinx.com -library ip -module_name hbm_0 -dir $ipdir
  set ip [get_ips hbm_0]
  set d [list CONFIG.USER_HBM_DENSITY {4GB} CONFIG.USER_HBM_STACK {1} \
              CONFIG.USER_SWITCH_ENABLE_00 {TRUE} CONFIG.USER_APB_EN {true} \
              CONFIG.USER_EN_LOW_FREQ [expr {$mhz < 225 ? {TRUE} : {FALSE}}]]
  for {set i 1} {$i < 16} {incr i} { lappend d [format CONFIG.USER_SAXI_%02d $i] [expr {$i < $nports}] }
  set_property -dict $d $ip
  set_property CONFIG.USER_AXI_CLK_FREQ $mhz $ip
  foreach p {USER_HBM_DENSITY USER_SWITCH_ENABLE_00 USER_EN_LOW_FREQ USER_AXI_CLK_FREQ} {
    puts "hbm_0: $p = [get_property CONFIG.$p $ip]"
  }
  generate_target all $ip
  synth_ip $ip
}

# --- sources
read_verilog -sv [list $gen/lbm_lat_pkg.sv rtl/delay.sv rtl/fp_round_p.sv rtl/fp_add.sv \
    rtl/fp_mul.sv rtl/fp_div.sv rtl/sync_fifo.sv rtl/pf_fifo.sv $gen/lbm_dp.sv \
    rtl/mx/lbmx_enc.sv rtl/mx/lbmx_dec.sv rtl/lbmx_enc_off.sv rtl/lbm_mx_dp.sv rtl/lbm_ref.sv rtl/lbm_cu.sv \
    rtl/reg_slice.sv rtl/i2c_byte.sv rtl/lbm_top.sv synth/vcu128/uart_host.sv synth/vcu128/lbm_board.sv \
    $out/lbm_vcu128_top.sv]
read_xdc synth/vcu128/vcu128.xdc
read_xdc [expr {$mem eq {ddr} ? {synth/vcu128/vcu128_ddr4.xdc} : {synth/vcu128/vcu128_hbm.xdc}}]

# LBM_RESUME=1: start from the synthesised checkpoint of an earlier run in OUT
if {[info exists ::env(LBM_RESUME)] && [file exists $out/synth.dcp]} {
  open_checkpoint $out/synth.dcp
} else {
  # MMCM: 100 MHz in, VCO 800-1600 MHz; multiplier and divide must be
  # multiples of 1/8. Prefer 1200 MHz, else the highest VCO that works.
  set vco 0
  for {set v 1600} {$v >= 800} {incr v -25} { if {(8 * $v) % $mhz == 0 && $v >= 2 * $mhz} { if {$vco == 0 || $v == 1200} { set vco $v } } }
  if {(9600 % $mhz) == 0} { set vco 1200 }
  if {$vco == 0} { error "no MMCM setting gives $mhz MHz" }
  puts "MMCM VCO $vco MHz, divide [expr {double($vco) / $mhz}]"
  synth_design -top lbm_vcu128_top -part $part -flatten_hierarchy rebuilt -global_retiming on \
      -generic CORE_MHZ=$mhz -generic VCO_MHZ=$vco -generic MAX_NX=$max_nx -generic MAX_NY=$max_ny -generic MAXBEATS=$maxbeats -include_dirs rtl/mx
  report_utilization -file $out/util_synth.rpt
  report_timing_summary -max_paths 20 -file $out/timing_synth.rpt
  write_checkpoint -force $out/synth.dcp
}

# the HBM IP carries a debug core (xsdb); with no other debug core in the
# design its hub needs a free-running clock: the 100 MHz board clock
if {$mem eq "hbm"} {
  set_property C_CLK_INPUT_FREQ_HZ 100000000 [get_debug_cores dbg_hub]
  set_property C_ENABLE_CLK_DIVIDER false [get_debug_cores dbg_hub]
  set_property C_USER_SCAN_CHAIN 1 [get_debug_cores dbg_hub]
  connect_debug_port dbg_hub/clk [get_nets clk100_g]
}

# --- one pblock per unit, a whole SLR each, at most PER_SLR units per SLR;
# the register slices between a unit and the HBM ports stay free to cross
# With the DDR4 (banks 64-66, SLR0) the units start at SLR1 when they fit in
# the SLRs above: SLR0 keeps the DDR4 controller and the interconnect.
set slrs [lsort [get_slrs]]
set slr_base 0
if {$mem eq "ddr" && ($ncu + $per_slr - 1) / $per_slr < [llength $slrs]} { set slr_base 1 }
for {set k 0} {$k < $ncu} {incr k} {
  set s [expr {$k / $per_slr + $slr_base}]
  if {$s >= [llength $slrs]} { error "$ncu units at $per_slr per SLR do not fit" }
  set pb [create_pblock pb_cu$k]
  add_cells_to_pblock $pb [get_cells u_board/u_lbm/g_cu[$k].u_cu]
  resize_pblock $pb -add [lindex $slrs $s]
  puts "unit $k -> [lindex $slrs $s]"
}

# --- the register slices between a unit and its HBM ports (lbm_top SLICE
# stages per AXI channel): the last stage next to the HBM (SLR0), the first
# in the unit's SLR, those between spread over the SLRs crossed. Left to the
# placer, the last stage of a unit two SLRs away sat far from its port and
# the port's ready crossed both boundaries in one cycle.
set nslice 3
foreach sl $slrs { set pbs($sl) {} }
for {set k 0} {$k < $ncu} {incr k} {
  set s [expr {$k / $per_slr + $slr_base}]
  # u_sar, u_saw, u_sw run unit -> HBM (stage 0 at the unit); u_sr and u_sb
  # run HBM -> unit (stage 0 at the HBM)
  foreach {dir pat} {up {(ar|aw|w)} down {(r|b)}} {
   for {set i 0} {$i < $nslice} {incr i} {
    set j [expr {$dir eq "up" ? $i : $nslice - 1 - $i}]
    set t [expr {$nslice > 1 ? int(round(double($s) * ($nslice - 1 - $j) / ($nslice - 1))) : 0}]
    set c [get_cells -quiet -hier -regexp "u_board/u_lbm/g_cu\\\[$k\\\]\\.g_lane\\\[\\d+\\\]\\.u_s$pat/g_st\\.g_s\\\[$i\\\]\\..*"]
    if {[llength $c] == 0} { puts "WARNING: no $dir slice cells for unit $k stage $i" ; continue }
    set sl [lindex $slrs $t]
    if {[llength $pbs($sl)] == 0} {
      set pbs($sl) [create_pblock pb_rs_[string map {SLR {}} $sl]]
      resize_pblock $pbs($sl) -add $sl
    }
    add_cells_to_pblock $pbs($sl) $c
    puts "unit $k $dir slice stage $i ([llength $c] cells) -> $sl"
   }
  }
}

if {$effort eq "explore"} {
  opt_design -directive Explore
  place_design -directive ExtraTimingOpt
  phys_opt_design -directive AggressiveExplore
  route_design -directive AggressiveExplore
  phys_opt_design -directive AggressiveExplore
} else {
  opt_design
  place_design
  phys_opt_design
  route_design
  phys_opt_design
}

report_utilization -file $out/util_impl.rpt
report_utilization -hierarchical -hierarchical_depth 4 -file $out/util_impl_hier.rpt
report_timing_summary -max_paths 50 -file $out/timing_impl.rpt
report_timing -max_paths 50 -nworst 1 -sort_by group -file $out/timing_paths.rpt
report_drc -file $out/drc.rpt
report_power -file $out/power.rpt
write_checkpoint -force $out/impl.dcp

set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -hold]]
set ok  [expr {$wns >= 0 && $whs >= 0}]
set fh [open $out/timing_check.txt w]
puts $fh "[expr {$ok ? {MET} : {VIOLATED}}] ncu=$ncu mhz=$mhz mx=$mx pack=$pack mem=$mem WNS=$wns WHS=$whs"
close $fh
puts "TIMING [expr {$ok ? {MET} : {VIOLATED}}] ncu=$ncu mhz=$mhz WNS=$wns WHS=$whs"
write_bitstream -force $out/lbm.bit
