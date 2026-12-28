// ============================================================================
// plate_spi_bridge.v
// Dual-clock 16 KB M9K crop buffer + Mode 0 (CPOL=0, CPHA=0) SPI Slave.
// Packet layout (16,416 bytes, little-endian):
//   [0..31]     32-byte header (magic 0xA55A, frame_id, det_logit, flags, 4 corners)
//   [32..16415] 8,192 x uint16 RGB565 pixels (128x64 row-major)
// ============================================================================
module plate_spi_bridge (
    // Write side (VGA pixel clock for bring-up, or cropper clock in Step 3)
    input  wire        wr_clk,
    input  wire        wr_rst,
    input  wire        wr_en,
    input  wire [12:0] wr_addr,           // 0..8191
    input  wire [15:0] wr_data,           // RGB565
    input  wire        crop_done,         // 1-cycle pulse AFTER final pixel write
    output wire        buf_ready_for_write,

    // Frame metadata (valid on crop_done in wr_clk domain)
    input  wire signed [15:0] meta_det_logit,
    input  wire        [15:0] meta_flags,
    input  wire        [15:0] meta_tl_x,
    input  wire        [15:0] meta_tl_y,
    input  wire        [15:0] meta_tr_x,
    input  wire        [15:0] meta_tr_y,
    input  wire        [15:0] meta_br_x,
    input  wire        [15:0] meta_br_y,
    input  wire        [15:0] meta_bl_x,
    input  wire        [15:0] meta_bl_y,

    // SPI / System side (50 MHz sys_clk -> 12.5x oversampling @ 4 MHz SCLK)
    input  wire        sys_clk,
    input  wire        sys_rst,
    input  wire        spi_sclk,
    input  wire        spi_cs_n,
    output wire        spi_miso,
    output reg         frame_ready
);

    localparam [14:0] HDR_BYTES   = 15'd32;
    localparam [14:0] TOTAL_BYTES = 15'd16416;

    // ------------------------------------------------------------------------
    // 1. 16 KB Dual-Clock M9K Buffer (8192 x 16-bit RGB565)
    // ------------------------------------------------------------------------
    (* ramstyle = "M9K" *) reg [15:0] crop_mem [0:8191];
    reg [15:0] bram_rd_data;

    // CDC: sync frame_ready + cs_active back into wr_clk domain
    reg [1:0] fr_sync_wr;
    reg [1:0] cs_sync_wr;
    always @(posedge wr_clk or posedge wr_rst) begin
        if (wr_rst) begin
            fr_sync_wr <= 2'b00;
            cs_sync_wr <= 2'b11;
        end else begin
            fr_sync_wr <= {fr_sync_wr[0], frame_ready};
            cs_sync_wr <= {cs_sync_wr[0], spi_cs_n};
        end
    end

    assign buf_ready_for_write = (~fr_sync_wr[1]) && cs_sync_wr[1];

    // Write port + metadata latch (wr_clk domain)
    reg        wr_done_tog;
    reg [15:0] lat_frame_id;
    reg [15:0] lat_det_logit, lat_flags;
    reg [15:0] lat_tl_x, lat_tl_y, lat_tr_x, lat_tr_y;
    reg [15:0] lat_br_x, lat_br_y, lat_bl_x, lat_bl_y;

    always @(posedge wr_clk or posedge wr_rst) begin
        if (wr_rst) begin
            wr_done_tog   <= 1'b0;
            lat_frame_id  <= 16'd0;
            lat_det_logit <= 16'd0;
            lat_flags     <= 16'd0;
            lat_tl_x      <= 16'd0; lat_tl_y <= 16'd0;
            lat_tr_x      <= 16'd0; lat_tr_y <= 16'd0;
            lat_br_x      <= 16'd0; lat_br_y <= 16'd0;
            lat_bl_x      <= 16'd0; lat_bl_y <= 16'd0;
        end else begin
            if (wr_en && buf_ready_for_write) begin
                crop_mem[wr_addr] <= wr_data;
            end
            if (crop_done && buf_ready_for_write) begin
                wr_done_tog   <= ~wr_done_tog;
                lat_frame_id  <= lat_frame_id + 16'd1;
                lat_det_logit <= meta_det_logit;
                lat_flags     <= meta_flags;
                lat_tl_x      <= meta_tl_x; lat_tl_y <= meta_tl_y;
                lat_tr_x      <= meta_tr_x; lat_tr_y <= meta_tr_y;
                lat_br_x      <= meta_br_x; lat_br_y <= meta_br_y;
                lat_bl_x      <= meta_bl_x; lat_bl_y <= meta_bl_y;
            end
        end
    end

    // ------------------------------------------------------------------------
    // 2. SPI Input Synchronizers & Handshake (sys_clk domain)
    // ------------------------------------------------------------------------
    reg [2:0] sclk_sync;
    reg [2:0] cs_sync;
    reg [2:0] done_tog_sync;

    always @(posedge sys_clk or posedge sys_rst) begin
        if (sys_rst) begin
            sclk_sync     <= 3'b000;
            cs_sync       <= 3'b111;
            done_tog_sync <= 3'b000;
        end else begin
            sclk_sync     <= {sclk_sync[1:0], spi_sclk};
            cs_sync       <= {cs_sync[1:0], spi_cs_n};
            done_tog_sync <= {done_tog_sync[1:0], wr_done_tog};
        end
    end

    wire sclk_fall     = (sclk_sync[2:1] == 2'b10);
    wire cs_active     = ~cs_sync[1];
    wire cs_rise       = (cs_sync[2:1] == 2'b01);
    wire wr_done_pulse = (done_tog_sync[2] ^ done_tog_sync[1]);

    always @(posedge sys_clk or posedge sys_rst) begin
        if (sys_rst) begin
            frame_ready <= 1'b0;
        end else if (cs_rise) begin
            frame_ready <= 1'b0;      // ESP32 finished reading -> unlock buffer
        end else if (wr_done_pulse) begin
            frame_ready <= 1'b1;      // New crop ready -> assert FRAME_READY
        end
    end

    // ------------------------------------------------------------------------
    // 3. SPI Mode 0 Shift Engine + Lookahead BRAM Read
    // ------------------------------------------------------------------------
    reg [14:0] byte_idx;
    reg [2:0]  bit_cnt;
    reg [7:0]  shift_reg;

    wire [14:0] next_byte_idx = byte_idx + 15'd1;
    wire [14:0] pix_byte_off  = (next_byte_idx >= HDR_BYTES) ? (next_byte_idx - HDR_BYTES) : 15'd0;
    wire [12:0] bram_rd_addr  = pix_byte_off[13:1];

    always @(posedge sys_clk) begin
        bram_rd_data <= crop_mem[bram_rd_addr];
    end

    reg [7:0] next_hdr_byte;
    always @(*) begin
        case (next_byte_idx[4:0])
            5'd0:  next_hdr_byte = 8'h5A;                // magic = 0xA55A (LE)
            5'd1:  next_hdr_byte = 8'hA5;
            5'd2:  next_hdr_byte = lat_frame_id[7:0];
            5'd3:  next_hdr_byte = lat_frame_id[15:8];
            5'd4:  next_hdr_byte = lat_det_logit[7:0];
            5'd5:  next_hdr_byte = lat_det_logit[15:8];
            5'd6:  next_hdr_byte = lat_flags[7:0];
            5'd7:  next_hdr_byte = lat_flags[15:8];
            5'd8:  next_hdr_byte = lat_tl_x[7:0];
            5'd9:  next_hdr_byte = lat_tl_x[15:8];
            5'd10: next_hdr_byte = lat_tl_y[7:0];
            5'd11: next_hdr_byte = lat_tl_y[15:8];
            5'd12: next_hdr_byte = lat_tr_x[7:0];
            5'd13: next_hdr_byte = lat_tr_x[15:8];
            5'd14: next_hdr_byte = lat_tr_y[7:0];
            5'd15: next_hdr_byte = lat_tr_y[15:8];
            5'd16: next_hdr_byte = lat_br_x[7:0];
            5'd17: next_hdr_byte = lat_br_x[15:8];
            5'd18: next_hdr_byte = lat_br_y[7:0];
            5'd19: next_hdr_byte = lat_br_y[15:8];
            5'd20: next_hdr_byte = lat_bl_x[7:0];
            5'd21: next_hdr_byte = lat_bl_x[15:8];
            5'd22: next_hdr_byte = lat_bl_y[7:0];
            5'd23: next_hdr_byte = lat_bl_y[15:8];
            default: next_hdr_byte = 8'h00;              // bytes 24..31 reserved
        endcase
    end

    wire [7:0] next_pix_byte = pix_byte_off[0] ? bram_rd_data[15:8] : bram_rd_data[7:0];
    wire [7:0] next_byte_val = (next_byte_idx < HDR_BYTES)   ? next_hdr_byte :
                               (next_byte_idx < TOTAL_BYTES) ? next_pix_byte : 8'h00;

    always @(posedge sys_clk or posedge sys_rst) begin
        if (sys_rst) begin
            byte_idx  <= 15'd0;
            bit_cnt   <= 3'd0;
            shift_reg <= 8'h5A;
        end else if (!cs_active) begin
            byte_idx  <= 15'd0;
            bit_cnt   <= 3'd0;
            shift_reg <= 8'h5A;       // Preload byte 0 so MSB is valid before 1st SCLK rise
        end else if (sclk_fall) begin
            if (bit_cnt == 3'd7) begin
                bit_cnt   <= 3'd0;
                byte_idx  <= next_byte_idx;
                shift_reg <= next_byte_val;
            end else begin
                bit_cnt   <= bit_cnt + 3'd1;
                shift_reg <= {shift_reg[6:0], 1'b0};
            end
        end
    end

    assign spi_miso = cs_active ? shift_reg[7] : 1'bz;

endmodule