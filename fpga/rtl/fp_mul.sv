// a * b, IEEE-like format with EW/MW, round to nearest even, subnormals,
// Inf/NaN. Pipelined: unpack, two product stages (DSP registers), a fabric
// register for the product (the DSP output is slow), then fp_round_p (4);
// latency 8 + XLAT (extra output registers).
module fp_mul #(
    parameter int EW   = 8,
    parameter int MW   = 23,
    parameter int XLAT = 0,
    localparam int LATENCY = 8 + XLAT
) (
    input  logic           clk,
    input  logic [EW+MW:0] a,
    input  logic [EW+MW:0] b,
    output logic [EW+MW:0] y
);
    localparam int N    = 2 * MW + 2;
    localparam int XW   = EW + 4;
    localparam int BIAS = (1 << (EW - 1)) - 1;
    localparam logic [EW-1:0] EONES = '1;
    localparam logic [EW+MW:0] QNAN = {1'b0, EONES, 1'b1, {MW-1{1'b0}}};

    // ---- stage A: unpack, exponent, specials
    logic                 a_s, a_ovr;
    logic [MW:0]          a_ma, a_mb;
    logic signed [XW-1:0] a_et;
    logic [EW+MW:0]       a_ov;
    always_ff @(posedge clk) begin
        logic sa, sb;
        logic [EW-1:0] ea, eb;
        logic [MW-1:0] fa, fb;
        logic za, zb, ia, ib, na, nb;
        {sa, ea, fa} = a;
        {sb, eb, fb} = b;
        za = ea == 0 && fa == 0;      zb = eb == 0 && fb == 0;
        ia = ea == EONES && fa == 0;  ib = eb == EONES && fb == 0;
        na = ea == EONES && fa != 0;  nb = eb == EONES && fb != 0;
        a_s  <= sa ^ sb;
        a_ma <= {ea != 0, fa};
        a_mb <= {eb != 0, fb};
        a_et <= XW'(ea == 0 ? 1 : ea) + XW'(eb == 0 ? 1 : eb) - XW'(BIAS) + 1;
        a_ovr <= na || nb || ia || ib;
        a_ov  <= (na || nb || (ia && zb) || (ib && za)) ? QNAN : {sa ^ sb, EONES, {MW{1'b0}}};
    end

    // ---- stages M1, M2: product
    logic                 m1_s, m2_s, m1_ovr, m2_ovr;
    logic [N-1:0]         m1_p, m2_p;
    logic signed [XW-1:0] m1_et, m2_et;
    logic [EW+MW:0]       m1_ov, m2_ov;
    always_ff @(posedge clk) begin
        m1_p <= N'(a_ma) * N'(a_mb);
        m1_s <= a_s; m1_et <= a_et; m1_ovr <= a_ovr; m1_ov <= a_ov;
        m2_p <= m1_p;
        m2_s <= m1_s; m2_et <= m1_et; m2_ovr <= m1_ovr; m2_ov <= m1_ov;
    end

    // ---- stage M3: product in fabric registers (dont_touch: otherwise
    // synthesis absorbs them into the DSP as its output register)
    logic                 m3_s, m3_ovr;
    (* dont_touch = "true" *) logic [N-1:0] m3_p;
    logic signed [XW-1:0] m3_et;
    logic [EW+MW:0]       m3_ov;
    always_ff @(posedge clk) begin
        m3_p <= m2_p;
        m3_s <= m2_s; m3_et <= m2_et; m3_ovr <= m2_ovr; m3_ov <= m2_ov;
    end

    logic [EW+MW:0] r;
    fp_round_p #(.EW(EW), .MW(MW), .N(N), .XW(XW)) u_round (
        .clk, .sign(m3_s), .zsign(m3_s), .etop(m3_et), .m(m3_p),
        .ovr(m3_ovr), .ovr_val(m3_ov), .y(r));

    delay #(.W(EW+MW+1), .D(XLAT)) u_out (.clk(clk), .d(r), .q(y));
endmodule
