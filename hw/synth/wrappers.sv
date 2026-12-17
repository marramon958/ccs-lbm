// Synthesis wrappers: input registers in front of each block (its PIPE
// output stages are retimed into the logic), so every path is reg to reg.
module wrap_lbmx_enc #(parameter int F = 8, parameter int NC = 2, parameter int PIPE = 0) (
    input  logic clk,
    input  logic [9*32-1:0] g, input logic [5:0] E, input logic [3*28-1:0] t, input logic [9*F-1:0] r,
    output logic [165:0] word, output logic ok
);
    logic [9*32-1:0] g_r; logic [5:0] E_r; logic [3*28-1:0] t_r; logic [9*F-1:0] r_r;
    logic [9*18-1:0] k_unused;
    always_ff @(posedge clk) begin g_r <= g; E_r <= E; t_r <= t; r_r <= r; end
    lbmx_enc #(.F(F), .NC(NC), .PIPE(PIPE)) u (.clk, .g(g_r), .E(E_r), .t(t_r), .r(r_r), .word, .out_k(k_unused), .ok);
endmodule

module wrap_lbmx_dec #(parameter int PIPE = 0) (
    input logic clk, input logic [165:0] in_word, input logic [5:0] E,
    output logic [9*32-1:0] out_f
);
    logic [165:0] w_r; logic [5:0] E_r; logic [9*18-1:0] k_unused;
    always_ff @(posedge clk) begin w_r <= in_word; E_r <= E; end
    lbmx_dec #(.PIPE(PIPE)) u (.clk, .in_word(w_r), .E(E_r), .out_k(k_unused), .out_f);
endmodule

module wrap_fp16s_enc #(parameter int PIPE = 1) (input logic clk, input logic [9*32-1:0] in_f, output logic [9*16-1:0] out_c);
    logic [9*32-1:0] f_r;
    always_ff @(posedge clk) f_r <= in_f;
    fp16s_enc #(.PIPE(PIPE)) u (.clk, .in_f(f_r), .out_c);
endmodule

module wrap_fp16s_dec #(parameter int PIPE = 1) (input logic clk, input logic [9*16-1:0] in_c, output logic [9*32-1:0] out_f);
    logic [9*16-1:0] c_r;
    always_ff @(posedge clk) c_r <= in_c;
    fp16s_dec #(.PIPE(PIPE)) u (.clk, .in_c(c_r), .out_f);
endmodule

module wrap_mxc_enc #(parameter int PIPE = 1) (input logic clk, input logic [9*32-1:0] in_f, output logic [7:0] out_s, output logic [9*14-1:0] out_c);
    logic [9*32-1:0] f_r;
    always_ff @(posedge clk) f_r <= in_f;
    mxc_enc #(.PIPE(PIPE)) u (.clk, .in_f(f_r), .out_s, .out_c);
endmodule

module wrap_mxc_dec #(parameter int PIPE = 1) (input logic clk, input logic [7:0] in_s, input logic [9*14-1:0] in_c, output logic [9*32-1:0] out_f);
    logic [7:0] s_r; logic [9*14-1:0] c_r;
    always_ff @(posedge clk) begin s_r <= in_s; c_r <= in_c; end
    mxc_dec #(.PIPE(PIPE)) u (.clk, .in_s(s_r), .in_c(c_r), .out_f);
endmodule
