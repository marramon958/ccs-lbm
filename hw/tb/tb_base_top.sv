// Testbench top for the reference codecs (FP16S, MX cell block INT14).
module tb_base_top #(parameter int PIPE = 0) (
    input  logic            clk,
    input  logic [9*32-1:0] f_in,
    output logic [9*16-1:0] h_code,
    input  logic [9*16-1:0] h_in,
    output logic [9*32-1:0] h_out,
    output logic [7:0]      m_scale,
    output logic [9*14-1:0] m_code,
    input  logic [7:0]      m_sin,
    input  logic [9*14-1:0] m_cin,
    output logic [9*32-1:0] m_out
);
    fp16s_enc #(.PIPE(PIPE)) u_he (.clk, .in_f(f_in), .out_c(h_code));
    fp16s_dec #(.PIPE(PIPE)) u_hd (.clk, .in_c(h_in), .out_f(h_out));
    mxc_enc   #(.PIPE(PIPE)) u_me (.clk, .in_f(f_in), .out_s(m_scale), .out_c(m_code));
    mxc_dec   #(.PIPE(PIPE)) u_md (.clk, .in_s(m_sin), .in_c(m_cin), .out_f(m_out));
endmodule
