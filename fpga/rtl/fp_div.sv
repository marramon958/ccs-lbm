// a / b, IEEE-like format with EW/MW, round to nearest even, subnormals,
// Inf/NaN. Pipelined restoring division, one quotient bit per stage:
// latency 1 (normalise) + MW+4 (quotient bits) + 4 (fp_round_p) + XLAT
// (extra output registers).
module fp_div #(
    parameter int EW  = 8,
    parameter int MW  = 23,
    parameter int XLAT = 0,
    localparam int LATENCY = 1 + (MW + 4) + 4 + XLAT
) (
    input  logic           clk,
    input  logic [EW+MW:0] a,
    input  logic [EW+MW:0] b,
    output logic [EW+MW:0] y
);
    localparam int K    = MW + 3;         // quotient bits below the units bit
    localparam int S    = K + 1;          // quotient bits = stages
    localparam int N    = K + 2;          // quotient + sticky
    localparam int XW   = EW + 4;
    localparam int BIAS = (1 << (EW - 1)) - 1;
    localparam logic [EW-1:0] EONES = '1;

    function automatic int clz(logic [MW:0] v);
        int c;
        c = MW + 1;
        for (int i = 0; i <= MW; i++)
            if (v[i]) c = MW - i;
        return c;
    endfunction

    // special result kinds
    typedef enum logic [1:0] {K_NUM, K_ZERO, K_INF, K_NAN} kind_t;

    // stage 0 (combinational from the inputs)
    logic          sa, sb;
    logic [EW-1:0] ea, eb;
    logic [MW-1:0] fa, fb;
    logic [MW:0]   ma, mb;
    int            la, lb;
    kind_t         k0;

    always_comb begin
        {sa, ea, fa} = a;
        {sb, eb, fb} = b;
        ma = {ea != 0, fa};
        mb = {eb != 0, fb};
        la = clz(ma);
        lb = clz(mb);
        if ((ea == EONES && fa != 0) || (eb == EONES && fb != 0) ||
            (ea == EONES && eb == EONES) || (ma == 0 && mb == 0))
            k0 = K_NAN;
        else if (ea == EONES || mb == 0)
            k0 = K_INF;
        else if (eb == EONES || ma == 0)
            k0 = K_ZERO;
        else
            k0 = K_NUM;
    end

    // pipeline registers: index i holds the state entering bit stage i
    logic [MW+1:0]        r   [S+1];
    logic [MW:0]          dv  [S+1];
    logic [S-1:0]         q   [S+1];
    logic signed [XW-1:0] et  [S+1];
    logic                 sg  [S+1];
    kind_t                kd  [S+1];

    always_ff @(posedge clk) begin
        r[0]  <= {1'b0, ma << la};
        dv[0] <= mb << lb;
        q[0]  <= '0;
        et[0] <= XW'(ea == 0 ? 1 : ea) - XW'(la) - XW'(eb == 0 ? 1 : eb) + XW'(lb) + XW'(BIAS);
        sg[0] <= sa ^ sb;
        kd[0] <= k0;
        for (int i = 0; i < S; i++) begin
            logic ge;
            logic [MW+1:0] rr;
            ge = r[i] >= {1'b0, dv[i]};
            rr = ge ? r[i] - {1'b0, dv[i]} : r[i];
            r[i+1]  <= rr << 1;
            dv[i+1] <= dv[i];
            q[i+1]  <= {q[i][S-2:0], ge};
            et[i+1] <= et[i];
            sg[i+1] <= sg[i];
            kd[i+1] <= kd[i];
        end
    end

    logic [EW+MW:0] ov, res;
    always_comb begin
        case (kd[S])
            K_NAN:   ov = {1'b0, EONES, 1'b1, {MW-1{1'b0}}};
            K_INF:   ov = {sg[S], EONES, {MW{1'b0}}};
            default: ov = {sg[S], {EW+MW{1'b0}}};
        endcase
    end
    fp_round_p #(.EW(EW), .MW(MW), .N(N), .XW(XW)) u_round (
        .clk, .sign(sg[S]), .zsign(sg[S]), .etop(et[S]), .m({q[S], r[S] != 0}),
        .ovr(kd[S] != K_NUM), .ovr_val(ov), .y(res));

    delay #(.W(EW+MW+1), .D(XLAT)) u_out (.clk(clk), .d(res), .q(y));
endmodule
