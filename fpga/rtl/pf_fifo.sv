// FIFO on a RAM with an RL-cycle read (registered RAM outputs, for timing),
// first-word fall-through through a small register stage that is refilled
// ahead of the pops. dout/head_valid show the oldest entry; count includes
// the entries in flight and in the stage.
//
// Used as a FIFO (pop when the consumer takes the head) and as a delay line
// of run-time length (push and pop together once the line holds its length).
module pf_fifo #(
    parameter int    W     = 512,
    parameter int    DEPTH = 1024,
    parameter int    RL    = 2,          // RAM read latency, >= 1
    parameter string STYLE = "block",    // "block", "ultra" or "distributed"
    localparam int   CW    = $clog2(DEPTH + 1)
) (
    input  logic          clk,
    input  logic          rst,
    input  logic          push,
    input  logic [W-1:0]  din,
    input  logic          pop,           // only when head_valid
    output logic [W-1:0]  dout,
    output logic          head_valid,
    output logic          head_valid2,   // at least two entries in the stage
    output logic [CW-1:0] count,
    output logic          full
);
    localparam int AW = $clog2(DEPTH);
    // URAM: one more register in the fabric after the RAM's own (Vivado puts
    // those inside the URAM cascade, far from the stage it feeds)
    localparam int PL = STYLE == "ultra" ? RL + 1 : RL;   // read pipeline length
    localparam int SD = PL + 3;          // stage entries (two heads at one pop a cycle)
    localparam int SW = $clog2(SD + 1);

    logic [AW-1:0] wp, rp;
    logic [CW-1:0] n_ram;                // written, read not issued
    logic          issue;
    logic [PL-1:0] vpipe;                // reads in flight
    logic [W-1:0]  rdata;
    logic [W-1:0]  stage [SD];
    logic [SW-1:0] n_stage, n_fly;

    always_comb begin
        n_fly = '0;
        for (int i = 0; i < PL; i++) n_fly = n_fly + SW'(vpipe[i]);
    end
    assign issue      = n_ram != 0 && (32'(n_stage) + 32'(n_fly)) < SD;
    assign head_valid = n_stage != 0;
    assign head_valid2 = n_stage >= 2;
    assign dout       = stage[0];
    assign full       = count == CW'(DEPTH);

    // RAM with RL registered read stages
    if (STYLE == "ultra") begin : g_uram
        (* ram_style = "ultra" *) logic [W-1:0] mem [0:DEPTH-1];
        logic [W-1:0] rr [RL];
        (* dont_touch = "true" *) logic [W-1:0] fr;
        always_ff @(posedge clk) begin
            if (push) mem[wp] <= din;
            rr[0] <= mem[rp];
            for (int i = 1; i < RL; i++) rr[i] <= rr[i-1];
            fr <= rr[RL-1];
        end
        assign rdata = fr;
    end else if (STYLE == "distributed") begin : g_lut
        (* ram_style = "distributed" *) logic [W-1:0] mem [0:DEPTH-1];
        logic [W-1:0] rr [RL];
        always_ff @(posedge clk) begin
            if (push) mem[wp] <= din;
            rr[0] <= mem[rp];
            for (int i = 1; i < RL; i++) rr[i] <= rr[i-1];
        end
        assign rdata = rr[RL-1];
    end else begin : g_bram
        (* ram_style = "block" *) logic [W-1:0] mem [0:DEPTH-1];
        logic [W-1:0] rr [RL];
        always_ff @(posedge clk) begin
            if (push) mem[wp] <= din;
            rr[0] <= mem[rp];
            for (int i = 1; i < RL; i++) rr[i] <= rr[i-1];
        end
        assign rdata = rr[RL-1];
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            wp <= '0; rp <= '0; n_ram <= '0; vpipe <= '0; n_stage <= '0; count <= '0;
        end else begin
            if (push) wp <= wp == AW'(DEPTH - 1) ? '0 : wp + 1'b1;
            if (issue) rp <= rp == AW'(DEPTH - 1) ? '0 : rp + 1'b1;
            n_ram <= n_ram + CW'(push) - CW'(issue);
            for (int i = PL - 1; i > 0; i--) vpipe[i] <= vpipe[i-1];
            vpipe[0] <= issue;
            count <= count + CW'(push) - CW'(pop);
            // synthesis translate_off
            if (push && !pop && count == CW'(DEPTH)) $error("pf_fifo: push when full (DEPTH %0d)", DEPTH);
            // synthesis translate_on
            // stage: shift out on pop, append the arriving word
            begin
                logic [SW-1:0] n;
                n = n_stage;
                if (pop) begin
                    for (int i = 0; i < SD - 1; i++) stage[i] <= stage[i+1];
                    n = n - 1'b1;
                end
                if (vpipe[PL-1]) begin
                    stage[int'(n)] <= rdata;
                    n = n + 1'b1;
                end
                n_stage <= n;
            end
        end
    end
endmodule
