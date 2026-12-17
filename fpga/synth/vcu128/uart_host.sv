// Host link of the board design over the VCU128's USB UART (8N1, DIV clock
// cycles per bit, changeable at run time). One command at a time, in order;
// little-endian fields:
//
//   'S' 0x53                         sync: waits until every HBM write has
//                                    its response, then answers 2 bytes:
//                                    0x4C, {5'b0, rx_overrun, err, hbm_ready}
//   'W' 0x57 a16 d32                 lbm_top register write (no answer)
//   'R' 0x52 a16                     lbm_top register read: answers d32
//   'P' 0x50 a40 n32 + n*32 bytes    writes n 32-byte lines to the HBM from
//                                    byte address a (+32 per line)
//   'G' 0x47 a40 n32                 reads n lines: answers n*32 bytes
//   'B' 0x42 d16                     answers 0x62 at the current rate, then
//                                    uses d clock cycles per bit
//
// A command left incomplete for TIMEOUT cycles is dropped; unknown command
// bytes are ignored, so the host resynchronizes by sending 'S' until it gets
// an answer. err is sticky: an error response from the HBM (cleared by 'S').
// rx_overrun is sticky too: a byte lost because the RX FIFO was full.
module uart_host #(
    parameter int AW      = 33,
    parameter int DIV     = 50,          // 300 MHz / 6 Mbaud
    parameter int TIMEOUT = 30_000_000,  // 0.1 s at 300 MHz
    parameter int RXF     = 1024,        // RX FIFO bytes
    parameter int TXF     = 128          // TX FIFO bytes
) (
    input  logic           clk,
    input  logic           rst,
    input  logic           hbm_ready,
    input  logic           rxd,
    output logic           txd,
    // AXI4-Lite master to lbm_top's registers
    output logic [11:0]    t_awaddr,
    output logic           t_awvalid,
    input  logic           t_awready,
    output logic [31:0]    t_wdata,
    output logic           t_wvalid,
    input  logic           t_wready,
    input  logic           t_bvalid,
    output logic           t_bready,
    output logic [11:0]    t_araddr,
    output logic           t_arvalid,
    input  logic           t_arready,
    input  logic [31:0]    t_rdata,
    input  logic           t_rvalid,
    output logic           t_rready,
    // AXI4 master on the HBM, single beats of 32 bytes
    output logic [AW-1:0]  m_araddr,
    output logic           m_arvalid,
    input  logic           m_arready,
    input  logic [255:0]   m_rdata,
    input  logic [1:0]     m_rresp,
    input  logic           m_rvalid,
    output logic           m_rready,
    output logic [AW-1:0]  m_awaddr,
    output logic           m_awvalid,
    input  logic           m_awready,
    output logic [255:0]   m_wdata,
    output logic           m_wvalid,
    input  logic           m_wready,
    input  logic [1:0]     m_bresp,
    input  logic           m_bvalid,
    output logic           m_bready
);
    logic [15:0] div;                    // clock cycles per bit

    // ------------------------------------------------------------ UART RX
    (* ASYNC_REG = "TRUE" *) logic [2:0] rxs;
    always_ff @(posedge clk) rxs <= {rxs[1:0], rxd};
    logic rx_in;
    assign rx_in = rxs[2];
    logic        rx_busy, rx_stb;
    logic [3:0]  rx_bit;
    logic [15:0] rx_cnt;
    logic [7:0]  rx_sh, rx_byte;
    always_ff @(posedge clk) begin
        rx_stb <= 1'b0;
        if (rst) begin
            rx_busy <= 1'b0;
        end else if (!rx_busy) begin
            if (!rx_in) begin            // start bit: sample in the middle of each bit
                rx_busy <= 1'b1; rx_bit <= 4'd0; rx_cnt <= div >> 1;
            end
        end else if (rx_cnt != 0) begin
            rx_cnt <= rx_cnt - 1'b1;
        end else begin
            rx_cnt <= div - 1'b1;
            rx_bit <= rx_bit + 1'b1;
            if (rx_bit == 4'd0) begin
                if (rx_in) rx_busy <= 1'b0;          // glitch, not a start bit
            end else if (rx_bit <= 4'd8) begin
                rx_sh <= {rx_in, rx_sh[7:1]};
            end else begin                           // stop bit
                rx_busy <= 1'b0; rx_stb <= 1'b1; rx_byte <= rx_sh;
            end
        end
    end

    logic       rf_pop, rf_empty, rf_full, overrun;
    logic [7:0] rf_dout;
    sync_fifo #(.W(8), .DEPTH(RXF)) u_rxf (
        .clk, .rst, .push(rx_stb), .din(rx_byte), .pop(rf_pop), .dout(rf_dout),
        .empty(rf_empty), .full(rf_full), .count());

    // ------------------------------------------------------------ UART TX
    logic       tf_push, tf_pop, tf_empty, tf_full;
    logic [7:0] tf_din, tf_dout;
    logic [$clog2(TXF+1)-1:0] tf_count;
    sync_fifo #(.W(8), .DEPTH(TXF)) u_txf (
        .clk, .rst, .push(tf_push), .din(tf_din), .pop(tf_pop), .dout(tf_dout),
        .empty(tf_empty), .full(tf_full), .count(tf_count));
    logic        tx_busy;
    logic [3:0]  tx_bit;
    logic [15:0] tx_cnt;
    logic [8:0]  tx_sh;
    assign tf_pop = !tx_busy && !tf_empty && !rst;
    always_ff @(posedge clk) begin
        if (rst) begin
            tx_busy <= 1'b0; txd <= 1'b1;
        end else if (!tx_busy) begin
            txd <= 1'b1;
            if (!tf_empty) begin
                tx_busy <= 1'b1; tx_sh <= {1'b1, tf_dout}; txd <= 1'b0;
                tx_bit <= 4'd0; tx_cnt <= div - 1'b1;
            end
        end else if (tx_cnt != 0) begin
            tx_cnt <= tx_cnt - 1'b1;
        end else if (tx_bit == 4'd9) begin
            tx_busy <= 1'b0; txd <= 1'b1;            // end of the stop bit
        end else begin
            txd <= tx_sh[0]; tx_sh <= {1'b1, tx_sh[8:1]};
            tx_bit <= tx_bit + 1'b1; tx_cnt <= div - 1'b1;
        end
    end

    // ------------------------------------------------------------ commands
    typedef enum logic [3:0] {
        C_CMD, C_ARG, C_SYNC, C_LW, C_LWB, C_LR, C_LRR, C_PUT,
        C_GAR, C_GR, C_GTX, C_TXB, C_BAUD
    } cst_t;
    cst_t st;
    logic [7:0]   cmd;
    logic [3:0]   nargs, ai;
    logic [71:0]  args;
    logic [31:0]  timer;
    logic [AW-1:0] addr;
    logic [31:0]  nlines;
    logic [255:0] line;                   // 'P': bytes in, 'G': bytes out
    logic [5:0]   bi;                     // byte in line / reply
    logic         lfull;                  // 'P': line complete, not yet issued
    logic [7:0]   bcnt;                   // HBM writes without a response
    logic         err;
    logic [2:0]   nrep;                   // bytes of a short reply
    logic [31:0]  rep;
    logic         baud_pend;              // 'B' answered, divider not yet changed

    wire byte_in = !rf_empty && rf_pop;
    always_comb begin
        rf_pop = 1'b0;
        case (st)
        C_CMD, C_ARG: rf_pop = !rf_empty;
        C_PUT:        rf_pop = !rf_empty && !lfull && nlines != 0 && ai == 0;
        default:      ;
        endcase
    end

    always_comb begin
        tf_push = 1'b0; tf_din = 8'h00;
        case (st)
        C_SYNC: begin tf_push = bcnt == 0 && !m_awvalid && !m_wvalid && 32'(tf_count) <= TXF - 2; tf_din = 8'h4C; end
        C_TXB:  begin tf_push = !tf_full; tf_din = rep[7:0]; end
        C_GTX:  begin tf_push = !tf_full; tf_din = line[8*bi +: 8]; end
        C_BAUD: begin tf_push = !tf_full; tf_din = 8'h62; end
        default: ;
        endcase
    end

    assign t_bready = 1'b1;
    assign t_rready = 1'b1;
    assign m_rready = 1'b1;
    assign m_bready = 1'b1;

    always_ff @(posedge clk) begin
        if (rst) begin
            st <= C_CMD; div <= 16'(DIV); bcnt <= '0; err <= 1'b0; overrun <= 1'b0;
            t_awvalid <= 1'b0; t_wvalid <= 1'b0; t_arvalid <= 1'b0;
            m_arvalid <= 1'b0; m_awvalid <= 1'b0; m_wvalid <= 1'b0;
            lfull <= 1'b0; timer <= '0; baud_pend <= 1'b0;
        end else begin
            if (rx_stb && rf_full) overrun <= 1'b1;
            // HBM write responses, independent of the command state
            if (m_awvalid && m_awready) m_awvalid <= 1'b0;
            if (m_wvalid && m_wready)   m_wvalid  <= 1'b0;
            bcnt <= bcnt + 8'(lfull && !m_awvalid && !m_wvalid && bcnt != 8'hff) - 8'(m_bvalid);
            if (m_bvalid && m_bresp != 2'b00) err <= 1'b1;
            // timeout while waiting for bytes of a command
            if (byte_in || st == C_CMD) timer <= '0;
            else if (st == C_ARG || st == C_PUT) timer <= timer + 1'b1;

            case (st)
            C_CMD: if (byte_in) begin
                cmd <= rf_dout; ai <= '0;
                case (rf_dout)
                8'h53: st <= C_SYNC;
                8'h57: begin nargs <= 4'd6; st <= C_ARG; end
                8'h52: begin nargs <= 4'd2; st <= C_ARG; end
                8'h50, 8'h47: begin nargs <= 4'd9; st <= C_ARG; end
                8'h42: begin nargs <= 4'd2; st <= C_ARG; end
                default: ;
                endcase
            end
            C_ARG: begin
                if (byte_in) begin
                    args[8*ai +: 8] <= rf_dout;
                    ai <= ai + 1'b1;
                    if (ai == nargs - 1'b1) begin
                        case (cmd)
                        8'h57: st <= C_LW;
                        8'h52: st <= C_LR;
                        8'h50: st <= C_PUT;
                        8'h47: st <= C_GAR;
                        default: st <= C_BAUD;
                        endcase
                        bi <= '0;
                    end
                end else if (timer >= 32'(TIMEOUT)) st <= C_CMD;
            end
            C_SYNC: if (tf_push) begin
                rep <= {24'd0, 5'd0, overrun, err, hbm_ready}; nrep <= 3'd1;
                err <= 1'b0; overrun <= 1'b0; st <= C_TXB;
            end
            C_LW: begin
                t_awaddr <= args[11:0]; t_wdata <= args[47:16];
                t_awvalid <= 1'b1; t_wvalid <= 1'b1; st <= C_LWB;
            end
            C_LWB: begin
                if (t_awvalid && t_awready) t_awvalid <= 1'b0;
                if (t_wvalid && t_wready)   t_wvalid  <= 1'b0;
                if (t_bvalid) st <= C_CMD;
            end
            C_LR: begin t_araddr <= args[11:0]; t_arvalid <= 1'b1; st <= C_LRR; end
            C_LRR: begin
                if (t_arvalid && t_arready) t_arvalid <= 1'b0;
                if (t_rvalid) begin rep <= t_rdata; nrep <= 3'd4; st <= C_TXB; end
            end
            C_TXB: if (tf_push) begin
                rep <= rep >> 8; nrep <= nrep - 1'b1;
                if (nrep == 3'd1) st <= C_CMD;
            end
            C_PUT: begin
                if (ai != 0) begin                 // first cycle: take address and count
                    addr <= AW'(args[39:0]); nlines <= args[71:40]; ai <= '0;
                    if (args[71:40] == 0) st <= C_CMD;
                end else begin
                    if (byte_in) begin
                        line[8*bi +: 8] <= rf_dout;
                        bi <= bi + 1'b1;
                        if (bi == 6'd31) begin lfull <= 1'b1; bi <= '0; end
                    end else if (timer >= 32'(TIMEOUT)) begin
                        st <= C_CMD; lfull <= 1'b0;
                    end
                    if (lfull && !m_awvalid && !m_wvalid && bcnt != 8'hff) begin
                        m_awaddr <= addr; m_wdata <= line;
                        m_awvalid <= 1'b1; m_wvalid <= 1'b1;
                        addr <= addr + AW'(32); lfull <= 1'b0;
                        nlines <= nlines - 1'b1;
                        if (nlines == 32'd1) st <= C_CMD;
                    end
                end
            end
            C_GAR: begin
                if (ai != 0) begin
                    addr <= AW'(args[39:0]); nlines <= args[71:40]; ai <= '0;
                    if (args[71:40] == 0) st <= C_CMD;
                end else if (!m_arvalid) begin
                    m_araddr <= addr; m_arvalid <= 1'b1; st <= C_GR;
                end
            end
            C_GR: begin
                if (m_arvalid && m_arready) m_arvalid <= 1'b0;
                if (m_rvalid) begin
                    line <= m_rdata; bi <= '0;
                    if (m_rresp != 2'b00) err <= 1'b1;
                    st <= C_GTX;
                end
            end
            C_GTX: if (tf_push) begin
                bi <= bi + 1'b1;
                if (bi == 6'd31) begin
                    addr <= addr + AW'(32); nlines <= nlines - 1'b1;
                    st <= nlines == 32'd1 ? C_CMD : C_GAR;
                end
            end
            // 'B': the answer goes out at the old rate, then the new divider
            C_BAUD: if (tf_push) begin baud_pend <= 1'b1; st <= C_CMD; end
            default: st <= C_CMD;
            endcase
            if (baud_pend && tf_empty && !tx_busy) begin
                baud_pend <= 1'b0; div <= args[15:0];
            end
        end
    end
endmodule
