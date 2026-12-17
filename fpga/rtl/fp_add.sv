// a + b (sub = 1: a - b), IEEE-like format with EW/MW, round to nearest even,
// subnormals, Inf/NaN. Exact zero results are +0, except (-0) + (-0) = -0.
// Pipelined: input registers (the operands often come from far away: one
// result feeds many units), compare, order and specials, align, add, then
// fp_round_p (4); latency 9 + XLAT (extra output registers).
module fp_add #(
    parameter int EW   = 8,
    parameter int MW   = 23,
    parameter int XLAT = 0,
    localparam int LATENCY = 9 + XLAT
) (
    input  logic           clk,
    input  logic [EW+MW:0] a,
    input  logic [EW+MW:0] b,
    input  logic           sub,
    output logic [EW+MW:0] y
);
    localparam int N  = MW + 5;          // carry, hidden, MW, guard, round, sticky
    localparam int XW = EW + 4;
    localparam int DW = $clog2(N + 1);
    localparam logic [EW-1:0] EONES = '1;
    localparam logic [EW+MW:0] QNAN = {1'b0, EONES, 1'b1, {MW-1{1'b0}}};

    // ---- input registers
    logic [EW+MW:0] i_a, i_b;
    logic           i_sub;
    always_ff @(posedge clk) begin
        i_a <= a; i_b <= b; i_sub <= sub;
    end

    // ---- stage A1: magnitude compare and both exponent differences
    logic           p_sa, p_sb, p_swap;
    logic [EW-1:0]  p_ea, p_eb;
    logic [MW-1:0]  p_fa, p_fb;
    logic signed [EW+1:0] p_dab, p_dba;
    always_ff @(posedge clk) begin
        logic sb;
        logic [EW-1:0] ea, eb;
        sb = i_b[EW+MW] ^ i_sub;
        ea = i_a[EW+MW-1:MW]; eb = i_b[EW+MW-1:MW];
        p_swap <= i_b[EW+MW-1:0] > i_a[EW+MW-1:0];
        p_dab  <= (EW+2)'(ea == 0 ? 1 : int'(ea)) - (EW+2)'(eb == 0 ? 1 : int'(eb));
        p_dba  <= (EW+2)'(eb == 0 ? 1 : int'(eb)) - (EW+2)'(ea == 0 ? 1 : int'(ea));
        p_sa <= i_a[EW+MW]; p_sb <= sb; p_ea <= ea; p_eb <= eb;
        p_fa <= i_a[MW-1:0]; p_fb <= i_b[MW-1:0];
    end

    // ---- stage A2: order by magnitude, clamp the difference, specials
    logic           a_sx, a_sub, a_ovr;
    logic [EW-1:0]  a_ex;
    logic [MW:0]    a_mx, a_my;
    logic [DW-1:0]  a_d;
    logic [EW+MW:0] a_ov;
    always_ff @(posedge clk) begin
        logic sx, sy;
        logic [EW-1:0] ex, ey;
        logic [MW-1:0] fx, fy;
        logic signed [EW+1:0] d;
        {sx, ex, fx} = p_swap ? {p_sb, p_eb, p_fb} : {p_sa, p_ea, p_fa};
        {sy, ey, fy} = p_swap ? {p_sa, p_ea, p_fa} : {p_sb, p_eb, p_fb};
        d = p_swap ? p_dba : p_dab;
        a_d   <= d > (EW+2)'(N) ? DW'(N) : DW'(d);
        a_sx  <= sx;
        a_sub <= sx ^ sy;
        a_ex  <= ex == 0 ? EW'(1) : ex;
        a_mx  <= {ex != 0, fx};
        a_my  <= {ey != 0, fy};
        a_ovr <= ex == EONES || ey == EONES;
        if ((ex == EONES && fx != 0) || (ey == EONES && fy != 0) ||
            (ex == EONES && ey == EONES && (sx ^ sy)))
            a_ov <= QNAN;
        else
            a_ov <= {sx, EONES, {MW{1'b0}}};
    end

    // ---- stage B: align the smaller operand, sticky in its lsb
    logic           b_sx, b_sub, b_ovr;
    logic [EW-1:0]  b_ex;
    logic [N-1:0]   b_ax, b_ay;
    logic [EW+MW:0] b_ov;
    always_ff @(posedge clk) begin
        logic [2*N-1:0] ysh;
        ysh  = {1'b0, a_my, 3'b000, {N{1'b0}}} >> a_d;
        b_ax <= {1'b0, a_mx, 3'b000};
        b_ay <= ysh[2*N-1:N] | {{N-1{1'b0}}, |ysh[N-1:0]};
        b_sx <= a_sx; b_sub <= a_sub; b_ex <= a_ex; b_ovr <= a_ovr; b_ov <= a_ov;
    end

    // ---- stage C: add or subtract
    logic           c_sx, c_sub, c_ovr;
    logic [EW-1:0]  c_ex;
    logic [N-1:0]   c_sum;
    logic [EW+MW:0] c_ov;
    always_ff @(posedge clk) begin
        c_sum <= b_sub ? b_ax - b_ay : b_ax + b_ay;
        c_sx <= b_sx; c_sub <= b_sub; c_ex <= b_ex; c_ovr <= b_ovr; c_ov <= b_ov;
    end

    logic [EW+MW:0] r;
    fp_round_p #(.EW(EW), .MW(MW), .N(N), .XW(XW)) u_round (
        .clk, .sign(c_sx), .zsign(c_sub ? 1'b0 : c_sx), .etop(XW'(c_ex) + 1),
        .m(c_sum), .ovr(c_ovr), .ovr_val(c_ov), .y(r));

    delay #(.W(EW+MW+1), .D(XLAT)) u_out (.clk(clk), .d(r), .q(y));
endmodule
