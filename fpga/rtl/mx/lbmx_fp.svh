// The version of hw/rtl/lbmx_fp.svh this solver was validated with.
// Shared FP32 front end of the encoders (included inside each module).
// rsh: 24-bit significand shifted right by n, with the guard and sticky
// bits of what is shifted out; n >= 25 gives q = 0, guard 0, sticky 1.
function automatic logic [25:0] rsh(input logic [23:0] mt, input logic [9:0] n);
    logic [48:0] sh;
    logic [4:0] nn;
    nn = (n > 10'd25) ? 5'd25 : n[4:0];
    sh = {mt, 25'h0} >> nn;
    return {sh[48:25], sh[24], |sh[23:0]};   // {q[23:0], guard, sticky}
endfunction
