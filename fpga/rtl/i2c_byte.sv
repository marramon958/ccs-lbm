// Byte-level I2C master driven by the host (board power through the
// VCU128's I2C/PMBus). The host builds each
// transaction from commands and checks the status after each one; the
// protocol (mux, INA226, PMBus) lives in host/lbm_board.py.
//
// Command (one write):
//   bits 7:0   byte to send (WRITE)
//   bits 10:8  1 START (or repeated START), 2 STOP, 3 WRITE byte,
//              4 READ byte, 5 RECOVER (bus clear: up to 9 SCL pulses with
//              SDA released until a slave stuck mid-byte lets SDA go high,
//              then a STOP; accepted also after arbitration loss/timeout;
//              arbitration lost is set if SDA stays low)
//   bit  11    READ: 1 = answer NACK (last byte), 0 = ACK
// Status (read):
//   bit 0 busy, bit 1 NACK received (last WRITE), bit 2 arbitration lost,
//   bit 3 timeout (SCL held low by a slave for more than TMO cycles),
//   bit 4 SCL, bit 5 SDA (synchronised pins), bits 15:8 last byte read,
//   bits 31:24 = 0xA5 (the engine is present).
// Bits 1–3 are cleared by the next START. On arbitration loss or timeout the
// engine releases both lines and ignores commands until the next START.
// The bus is shared with the board's system controller (multi-master), so a
// START also fails (arbitration lost) when SDA is low at that point.
//
// One bit takes four quarter periods of Q cycles: set SDA with SCL low,
// release SCL (waiting while a slave stretches it), sample, pull SCL low.
module i2c_byte #(
    parameter int Q   = 600,         // quarter of the bit period, in cycles
    parameter int TMO = 1 << 24      // clock-stretch limit, in cycles
) (
    input  logic        clk,
    input  logic        rst,
    input  logic        cmd_v,
    input  logic [11:0] cmd,
    output logic [31:0] stat,
    input  logic        scl_i,
    input  logic        sda_i,
    output logic        scl_oe,       // 1: pull SCL low
    output logic        sda_oe        // 1: pull SDA low
);
    typedef enum logic [2:0] {IDLE, START, STOP, BITS, DEAD, RECOV} st_t;
    st_t st;
    logic [1:0] sub;                  // step within START/STOP/bit
    logic [3:0] bi;                   // bit index 0..8
    logic [8:0] tx, rx;
    logic       rd, nack, arb, tmo;
    logic [7:0] rdata;
    logic [$clog2(Q+1)-1:0] cnt;
    logic [$clog2(TMO+1)-1:0] scnt;
    logic       waith;                // waiting for SCL high before counting
    logic [1:0] scl_s, sda_s;

    always_ff @(posedge clk) begin
        scl_s <= {scl_s[0], scl_i};
        sda_s <= {sda_s[0], sda_i};
    end
    wire scl = scl_s[1], sda = sda_s[1];
    wire busy = st != IDLE && st != DEAD;
    assign stat = {8'hA5, 8'd0, rdata, 2'b00, sda, scl, tmo, arb, nack, busy};

    // one step done: SCL high reached (if waited for) and Q cycles counted
    wire tick = !waith && cnt == 0;

    always_ff @(posedge clk) begin
        if (rst) begin
            st <= IDLE; scl_oe <= 1'b0; sda_oe <= 1'b0;
            nack <= 1'b0; arb <= 1'b0; tmo <= 1'b0; rdata <= '0;
            cnt <= '0; waith <= 1'b0; scnt <= '0; sub <= '0; bi <= '0;
        end else begin
            if (cnt != 0 && !waith) cnt <= cnt - 1'b1;
            if (waith) begin
                if (scl) begin waith <= 1'b0; cnt <= ($clog2(Q+1))'(Q); end
                else if (scnt == ($clog2(TMO+1))'(TMO)) begin
                    tmo <= 1'b1; st <= DEAD; waith <= 1'b0;
                    scl_oe <= 1'b0; sda_oe <= 1'b0;
                end else scnt <= scnt + 1'b1;
            end
            case (st)
            IDLE, DEAD: if (cmd_v && (st == IDLE || cmd[10:8] == 3'd1 || cmd[10:8] == 3'd5)) begin
                sub <= '0; cnt <= ($clog2(Q+1))'(Q);
                case (cmd[10:8])
                3'd1: begin st <= START; nack <= 1'b0; arb <= 1'b0; tmo <= 1'b0;
                            sda_oe <= 1'b0; end              // release SDA
                3'd2: begin st <= STOP; sda_oe <= 1'b1; end  // SDA low (SCL is low)
                3'd3: begin st <= BITS; rd <= 1'b0; tx <= {cmd[7:0], 1'b1}; bi <= '0; end
                3'd4: begin st <= BITS; rd <= 1'b1; tx <= {8'hFF, cmd[11]}; bi <= '0; end
                3'd5: begin st <= RECOV; nack <= 1'b0; arb <= 1'b0; tmo <= 1'b0;
                            sda_oe <= 1'b0; bi <= '0; end
                default: st <= st;
                endcase
            end
            RECOV: if (tick) begin
                case (sub)
                2'd0: begin                                  // SCL low (SDA released)
                    scl_oe <= 1'b1; sub <= 2'd1; cnt <= ($clog2(Q+1))'(Q);
                    if (bi == 4'hF) begin                    // SDA free: STOP from here
                        scl_oe <= 1'b1; sda_oe <= 1'b1; st <= STOP; sub <= '0;
                    end
                end
                2'd1: begin scl_oe <= 1'b0; waith <= 1'b1; scnt <= '0; sub <= 2'd2; end
                2'd2: begin                                  // SCL high: is SDA free?
                    sub <= 2'd3; cnt <= ($clog2(Q+1))'(Q);
                    if (!sda && bi == 4'd8) begin            // still held after 9 pulses
                        arb <= 1'b1; st <= DEAD;
                    end else begin
                        rx[0] <= sda; bi <= bi + 1'b1;
                    end
                end
                default: begin                               // SCL low, then STOP or pulse again
                    scl_oe <= 1'b1; cnt <= ($clog2(Q+1))'(Q);
                    if (rx[0]) begin bi <= 4'hF; sub <= 2'd0; end  // SDA next, with SCL low
                    else sub <= 2'd1;
                end
                endcase
            end
            START: if (tick) begin
                sub <= sub + 1'b1; cnt <= ($clog2(Q+1))'(Q);
                case (sub)
                2'd0: begin scl_oe <= 1'b0; waith <= 1'b1; scnt <= '0; end
                2'd1: if (!sda) begin arb <= 1'b1; st <= DEAD; scl_oe <= 1'b0; end
                      else sda_oe <= 1'b1;                   // START: SDA falls, SCL high
                2'd2: scl_oe <= 1'b1;
                default: st <= IDLE;
                endcase
            end
            STOP: if (tick) begin
                sub <= sub + 1'b1; cnt <= ($clog2(Q+1))'(Q);
                case (sub)
                2'd0: begin scl_oe <= 1'b0; waith <= 1'b1; scnt <= '0; end
                2'd1: sda_oe <= 1'b0;                        // STOP: SDA rises, SCL high
                default: st <= IDLE;
                endcase
            end
            BITS: if (tick) begin
                case (sub)
                2'd0: begin                                  // SCL low: set SDA
                    sda_oe <= !tx[8 - bi]; sub <= 2'd1; cnt <= ($clog2(Q+1))'(Q);
                end
                2'd1: begin scl_oe <= 1'b0; waith <= 1'b1; scnt <= '0; sub <= 2'd2; end
                2'd2: begin                                  // SCL high: sample
                    rx[8 - bi] <= sda; sub <= 2'd3; cnt <= ($clog2(Q+1))'(Q);
                    // a bit we drive high but read low: another master won
                    if (tx[8 - bi] && !sda && (rd ? bi == 4'd8 : bi != 4'd8)) begin
                        arb <= 1'b1; st <= DEAD; scl_oe <= 1'b0; sda_oe <= 1'b0;
                    end
                end
                default: begin                               // SCL low again
                    scl_oe <= 1'b1; cnt <= ($clog2(Q+1))'(Q); sub <= 2'd0;
                    if (bi == 4'd8) begin
                        st <= IDLE;
                        if (rd) rdata <= rx[8:1]; else nack <= rx[0];
                    end
                    bi <= bi + 1'b1;
                end
                endcase
            end
            default: ;
            endcase
        end
    end
endmodule
