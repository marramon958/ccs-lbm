# Programs lbm.bit into the VCU128 (the xcvu37p on the hw_server's JTAG
# chain; fails if there is none or more than one).
#   vivado -mode batch -nojournal -nolog -source program.tcl -tclargs BIT [HW_SERVER_URL]
# Any Vivado that knows the part will do.
set bit [lindex $argv 0]
set url [expr {[llength $argv] > 1 ? [lindex $argv 1] : "localhost:3121"}]
open_hw_manager
connect_hw_server -url $url
set found {}
foreach t [get_hw_targets] {
  open_hw_target $t
  foreach d [get_hw_devices -quiet] {
    if {[string match -nocase xcvu37p* [get_property PART $d]]} { lappend found [list $t $d] }
  }
  close_hw_target
}
if {[llength $found] != 1} { error "expected one xcvu37p, found: $found" }
lassign [lindex $found 0] t d
open_hw_target $t
current_hw_device [get_hw_devices $d]
set_property PROGRAM.FILE $bit [current_hw_device]
set_property PROBES.FILE {} [current_hw_device]
program_hw_devices [current_hw_device]
puts "programmed $bit into $d on $t"
close_hw_target
