// Synchronous FIFO, first-word fall-through, with occupancy count.
module sync_fifo #(
    parameter int W = 32,
    parameter int DEPTH = 16,
    localparam int CW = $clog2(DEPTH + 1)
) (
    input  logic         clk,
    input  logic         rst,
    input  logic         push,
    input  logic [W-1:0] din,
    input  logic         pop,
    output logic [W-1:0] dout,
    output logic         empty,
    output logic         full,
    output logic [CW-1:0] count
);
    localparam int AW = DEPTH > 1 ? $clog2(DEPTH) : 1;
    logic [W-1:0] mem [DEPTH];
    logic [AW-1:0] rp, wp;
    assign empty = count == 0;
    assign full  = count == CW'(DEPTH);
    assign dout  = mem[rp];
    always_ff @(posedge clk) begin
        if (rst) begin
            rp <= '0; wp <= '0; count <= '0;
        end else begin
            if (push && !full) begin
                mem[wp] <= din;
                wp <= wp == AW'(DEPTH - 1) ? '0 : wp + 1'b1;
            end
            if (pop && !empty)
                rp <= rp == AW'(DEPTH - 1) ? '0 : rp + 1'b1;
            count <= count + CW'(push && !full) - CW'(pop && !empty);
        end
    end
endmodule
