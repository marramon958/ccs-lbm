// Unit test top of the FP units: FP32 and FP16 (IEEE half) instances.
module tb_fp (
    input  logic        clk,
    input  logic [31:0] a32, b32,
    input  logic        sub32,
    output logic [31:0] add32, mul32, div32,
    input  logic [15:0] a16, b16,
    input  logic        sub16,
    output logic [15:0] add16, mul16, div16
);
    fp_add #(.EW(8), .MW(23), .XLAT(0)) u_add32 (.clk, .a(a32), .b(b32), .sub(sub32), .y(add32));
    fp_mul #(.EW(8), .MW(23), .XLAT(0)) u_mul32 (.clk, .a(a32), .b(b32), .y(mul32));
    fp_div #(.EW(8), .MW(23), .XLAT(0)) u_div32 (.clk, .a(a32), .b(b32), .y(div32));
    fp_add #(.EW(5), .MW(10), .XLAT(0)) u_add16 (.clk, .a(a16), .b(b16), .sub(sub16), .y(add16));
    fp_mul #(.EW(5), .MW(10), .XLAT(0)) u_mul16 (.clk, .a(a16), .b(b16), .y(mul16));
    fp_div #(.EW(5), .MW(10), .XLAT(0)) u_div16 (.clk, .a(a16), .b(b16), .y(div16));
endmodule
