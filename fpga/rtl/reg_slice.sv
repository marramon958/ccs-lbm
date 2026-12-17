// Register slice for one valid/ready channel: S full-throughput stages, each
// a skid buffer (registered valid, data and ready), so that a channel can
// cross a long distance (an SLR boundary) at full rate.
module reg_slice #(
    parameter int W = 32,
    parameter int S = 1             // stages; 0 = wire
) (
    input  logic         clk,
    input  logic         rst,
    input  logic [W-1:0] s_data,
    input  logic         s_valid,
    output logic         s_ready,
    output logic [W-1:0] m_data,
    output logic         m_valid,
    input  logic         m_ready
);
    if (S == 0) begin : g_wire
        assign m_data = s_data; assign m_valid = s_valid; assign s_ready = m_ready;
    end else begin : g_st
        logic [W-1:0] d [S+1];
        logic         v [S+1], r [S+1];
        assign d[0] = s_data; assign v[0] = s_valid; assign s_ready = r[0];
        assign m_data = d[S]; assign m_valid = v[S]; assign r[S] = m_ready;
        for (genvar i = 0; i < S; i++) begin : g_s
            // no SRLs: a channel that is never stalled (read data) would
            // otherwise collapse its S stages into one SRL in one place
            (* shreg_extract = "no" *) logic [W-1:0] main_d, skid_d;
            logic         main_v, skid_v;
            always_ff @(posedge clk) begin
                if (rst) begin
                    main_v <= 1'b0; skid_v <= 1'b0;
                end else begin
                    // accept upstream while the skid register is empty
                    if (!skid_v) begin
                        if (main_v && !r[i+1]) begin
                            // output stalled: incoming word goes to the skid
                            if (v[i]) begin skid_v <= 1'b1; skid_d <= d[i]; end
                        end else begin
                            main_v <= v[i]; main_d <= d[i];
                        end
                    end else if (r[i+1]) begin
                        // drain the skid into the output register
                        main_v <= 1'b1; main_d <= skid_d; skid_v <= 1'b0;
                    end
                end
            end
            assign r[i]   = !skid_v;
            assign d[i+1] = main_d;
            assign v[i+1] = main_v;
        end
    end
endmodule
