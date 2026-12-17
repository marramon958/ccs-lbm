# Post-route timing closure on a routed checkpoint of build.tcl:
#   vivado -mode batch -source synth/vcu128/post_route.tcl -tclargs OUT [VCO_MULT DIVIDE]
# opens OUT/impl.dcp, optionally re-sets the MMCM (an old build whose
# 1200 / CORE_MHZ divide is not a multiple of 1/8), runs phys_opt / route
# rounds until the setup slack is met or stops improving, and writes
# OUT/post.dcp, OUT/timing_check_post.txt and, when met, OUT/lbm.bit.
set out [lindex $argv 0]
open_checkpoint $out/impl.dcp
if {[llength $argv] >= 3} {
  set_property CLKFBOUT_MULT_F [lindex $argv 1] [get_cells MMCM0]
  set_property CLKOUT0_DIVIDE_F [lindex $argv 2] [get_cells MMCM0]
}
proc wns {} { get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup] }
set best [wns]
puts "POST start WNS=$best"
foreach d {AggressiveExplore AlternateReplication AggressiveFanoutOpt AlternateFlowWithRetiming} {
  if {$best >= 0} break
  phys_opt_design -directive $d
  route_design -directive AggressiveExplore -tns_cleanup
  set w [wns]
  puts "POST $d WNS=$w"
  if {$w > $best} { set best $w }
}
report_timing_summary -max_paths 50 -file $out/timing_post.rpt
report_power -file $out/power_post.rpt
write_checkpoint -force $out/post.dcp
set w [wns]
set h [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -hold]]
set ok [expr {$w >= 0 && $h >= 0}]
set fh [open $out/timing_check_post.txt w]
puts $fh "[expr {$ok ? {MET} : {VIOLATED}}] post WNS=$w WHS=$h"
close $fh
if {$ok} { write_bitstream -force $out/lbm.bit }
