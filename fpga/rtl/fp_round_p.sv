// Pipelined round to nearest even and pack, IEEE-like format (EW exponent
// bits, MW fraction bits, bias 2^(EW-1)-1, subnormals, top exponent =
// Inf/NaN). Latency 4: leading-zero count, normalising shift, rounding
// increment, overflow and pack.
//
// Input: a magnitude m of N bits and etop, the biased exponent that bit N-1
// of m would have if it were the leading one: value = m * 2^(etop - bias -
// (N-1)). The low bits of m may hold a sticky bit; N >= MW+3. A zero m gives
// a zero of sign zsign. ovr = 1 replaces the result with ovr_val (special
// values decided by the unit).
module fp_round_p #(
    parameter int EW = 8,
    parameter int MW = 23,
    parameter int N  = 32,
    parameter int XW = EW + 4
) (
    input  logic                 clk,
    input  logic                 sign,
    input  logic                 zsign,
    input  logic signed [XW-1:0] etop,
    input  logic [N-1:0]         m,
    input  logic                 ovr,
    input  logic [EW+MW:0]       ovr_val,
    output logic [EW+MW:0]       y
);
    localparam int EMAX = (1 << EW) - 1;
    localparam int SHW  = $clog2(N + 1) + 1;

    // leading zeros: zero flag and count per 8-bit group, then the first
    // non-zero group from the top
    localparam int NG = (N + 7) / 8;
    function automatic int clz(logic [N-1:0] v);
        logic [NG*8-1:0] p;
        int c, g8;
        p = {v, {(NG*8-N){1'b0}}};
        c = N;
        for (int g = 0; g < NG; g++) begin       // lowest group first: the top one wins
            logic [7:0] b;
            b = p[g*8 +: 8];
            g8 = b[7] ? 0 : b[6] ? 1 : b[5] ? 2 : b[4] ? 3 : b[3] ? 4 : b[2] ? 5 : b[1] ? 6 : 7;
            if (b != 0) c = (NG - 1 - g) * 8 + g8;
        end
        return c;
    endfunction

    // ---- stage 1: leading zeros, shift direction and amount
    logic                 s1_sign, s1_zsign, s1_zero, s1_left, s1_ovr;
    logic [SHW-1:0]       s1_sh;
    logic signed [XW:0]   s1_eb;
    logic [N-1:0]         s1_m;
    logic [EW+MW:0]       s1_ov;
    always_ff @(posedge clk) begin
        int lz;
        logic signed [XW:0] e;
        lz = clz(m);
        e  = (XW+1)'(etop) - (XW+1)'(lz);
        s1_sign <= sign; s1_zsign <= zsign; s1_zero <= m == '0; s1_m <= m;
        s1_ovr <= ovr; s1_ov <= ovr_val;
        if (e >= 1) begin
            s1_eb <= e; s1_left <= 1'b1; s1_sh <= SHW'(lz);
        end else begin
            // subnormal: the leading one sits below the hidden position
            s1_eb <= 1;
            if (etop >= 1) begin s1_left <= 1'b1; s1_sh <= SHW'(etop - 1); end
            else begin
                s1_left <= 1'b0;
                s1_sh <= (1 - int'(etop)) > N ? SHW'(N) : SHW'(1 - int'(etop));
            end
        end
    end

    // ---- stage 2: normalising shift, guard and sticky
    logic                 s2_sign, s2_zsign, s2_zero, s2_ovr, s2_g, s2_st;
    logic [MW:0]          s2_mant;
    logic signed [XW:0]   s2_eb;
    logic [EW+MW:0]       s2_ov;
    always_ff @(posedge clk) begin
        logic [2*N-1:0] w;
        w = {s1_m, {N{1'b0}}};
        w = s1_left ? w << s1_sh : w >> s1_sh;
        s2_mant <= w[2*N-1 -: MW+1];
        s2_g    <= w[2*N-MW-2];
        s2_st   <= |w[2*N-MW-3:0];
        s2_sign <= s1_sign; s2_zsign <= s1_zsign; s2_zero <= s1_zero;
        s2_ovr <= s1_ovr; s2_ov <= s1_ov; s2_eb <= s1_eb;
    end

    // ---- stage 3: rounding increment (carry chain alone)
    logic                 s3_sign, s3_zsign, s3_zero, s3_ovr;
    logic [MW+1:0]        s3_mant;
    logic signed [XW:0]   s3_eb, s3_eb1;
    logic [EW+MW:0]       s3_ov;
    always_ff @(posedge clk) begin
        s3_mant <= {1'b0, s2_mant} + {{MW+1{1'b0}}, s2_g & (s2_st | s2_mant[0])};
        s3_eb  <= s2_eb;
        s3_eb1 <= s2_eb + 1;
        s3_sign <= s2_sign; s3_zsign <= s2_zsign; s3_zero <= s2_zero;
        s3_ovr <= s2_ovr; s3_ov <= s2_ov;
    end

    // ---- stage 4: carry out of the rounding, overflow, pack
    always_ff @(posedge clk) begin
        logic [MW+1:0] mant;
        logic signed [XW:0] eb;
        mant = s3_mant[MW+1] ? s3_mant >> 1 : s3_mant;
        eb   = s3_mant[MW+1] ? s3_eb1 : s3_eb;
        if (s3_ovr)
            y <= s3_ov;
        else if (s3_zero)
            y <= {s3_zsign, {EW+MW{1'b0}}};
        else if (eb >= (XW+1)'(EMAX))
            y <= {s3_sign, {EW{1'b1}}, {MW{1'b0}}};
        else
            y <= {s3_sign, mant[MW] ? eb[EW-1:0] : {EW{1'b0}}, mant[MW-1:0]};
    end
endmodule
