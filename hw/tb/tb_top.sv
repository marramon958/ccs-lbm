// Testbench top: encoder and decoder side by side, independent inputs.
module tb_top #(parameter int F = 8, parameter int NC = 2, parameter int PIPE = 0) (
    input  logic            clk,
    input  logic [9*32-1:0] g,
    input  logic [5:0]      E,
    input  logic [3*28-1:0] t,
    input  logic [9*F-1:0]  r,
    output logic [165:0]    enc_word,
    output logic [9*18-1:0] enc_k,
    output logic            enc_ok,
    input  logic [165:0]    dec_in,
    input  logic [5:0]      dec_E,
    output logic [9*18-1:0] dec_k,
    output logic [9*32-1:0] dec_f
);
    lbmx_enc #(.F(F), .NC(NC), .PIPE(PIPE)) u_enc (.clk, .g, .E, .t, .r, .word(enc_word), .out_k(enc_k), .ok(enc_ok));
    lbmx_dec #(.PIPE(PIPE)) u_dec (.clk, .in_word(dec_in), .E(dec_E), .out_k(dec_k), .out_f(dec_f));
endmodule
