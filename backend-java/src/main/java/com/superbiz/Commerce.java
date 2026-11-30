package com.superbiz;

import static org.springframework.http.HttpStatus.*;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.*;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.security.oauth2.jwt.Jwt;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.server.ResponseStatusException;

@Service
public class Commerce {
  final JdbcTemplate db;

  Commerce(JdbcTemplate db) {
    this.db = db;
  }

  static void require(Jwt user, String role) {
    if (!role.equals(user.getClaimAsString("role"))) throw new ResponseStatusException(FORBIDDEN);
  }

  Map<String, Object> one(String sql, Object... args) {
    return db.queryForList(sql, args).stream()
        .findFirst()
        .orElseThrow(() -> new ResponseStatusException(NOT_FOUND));
  }

  Map<String, Object> order(Jwt user, String id) {
    var row =
        one(
            "SELECT o.*,p.product_name,p.category FROM orders o JOIN products p USING(product_id)"
                + " WHERE order_id=?",
            id);
    if (!"reviewer".equals(user.getClaimAsString("role"))
        && !user.getSubject().equals(row.get("user_id")))
      throw new ResponseStatusException(NOT_FOUND);
    return row;
  }

  List<Map<String, Object>> orders(Jwt user, String owner) {
    if (!owner.equals(user.getSubject())) require(user, "reviewer");
    return db.queryForList(
        "SELECT o.*,p.product_name,p.category FROM orders o JOIN products p USING(product_id) WHERE"
            + " user_id=? ORDER BY order_id DESC LIMIT 100",
        owner);
  }

  Map<String, Object> eligibility(Jwt user, String id) {
    require(user, "customer");
    var row = order(user, id);
    return Map.of(
        "eligible",
        "Delivered".equals(row.get("order_status")),
        "policy",
        "return-intake-v1",
        "order_id",
        id);
  }

  void audit(String run, String stage, Jwt user) {
    db.update(
        "INSERT INTO audit_events(event_id,run_id,stage,actor) VALUES(?,?,?,?)",
        UUID.randomUUID().toString(),
        run,
        stage,
        user.getSubject());
  }

  private String fingerprint(String id, String reason) {
    try {
      return HexFormat.of()
          .formatHex(
              MessageDigest.getInstance("SHA-256")
                  .digest(("refund-v1\n" + id + "\n" + reason).getBytes(StandardCharsets.UTF_8)));
    } catch (NoSuchAlgorithmException e) {
      throw new IllegalStateException(e);
    }
  }

  @Transactional
  public Map<String, Object> prepare(Jwt user, String id, String reason, String key) {
    require(user, "customer");
    // Lock the authoritative order before checking or creating the unique draft.
    one(
        "SELECT order_id FROM orders WHERE order_id=? AND user_id=? FOR UPDATE",
        id,
        user.getSubject());
    String digest = fingerprint(id, reason);
    var old =
        db.queryForList(
            "SELECT fingerprint,run_id FROM idempotency_records WHERE owner=? AND request_key=? FOR"
                + " UPDATE",
            user.getSubject(),
            key);
    if (!old.isEmpty()) {
      if (!digest.equals(old.getFirst().get("fingerprint")))
        throw new ResponseStatusException(CONFLICT, "幂等键已绑定其他申请");
      return detail(user, (String) old.getFirst().get("run_id"));
    }
    var cases = db.queryForList("SELECT run_id,reason FROM refund_requests WHERE order_id=?", id);
    String run;
    if (cases.isEmpty()) {
      if (!Boolean.TRUE.equals(eligibility(user, id).get("eligible")))
        throw new ResponseStatusException(CONFLICT, "仅受理已送达订单");
      run = UUID.randomUUID().toString();
      db.update(
          "INSERT INTO refund_requests(run_id,owner,order_id,reason,status,policy)"
              + " VALUES(?,?,?,?,'draft','return-intake-v1')",
          run,
          user.getSubject(),
          id,
          reason);
      audit(run, "order_verified", user);
      audit(run, "draft", user);
    } else {
      if (!reason.equals(cases.getFirst().get("reason")))
        throw new ResponseStatusException(CONFLICT, "已有其他原因的工单");
      run = (String) cases.getFirst().get("run_id");
    }
    db.update(
        "INSERT INTO idempotency_records(owner,request_key,fingerprint,run_id) VALUES(?,?,?,?)",
        user.getSubject(),
        key,
        digest,
        run);
    return detail(user, run);
  }

  @Transactional(readOnly = true)
  public Map<String, Object> detail(Jwt user, String run) {
    var row =
        one(
            "SELECT r.*,o.order_status,p.product_name FROM refund_requests r JOIN orders o"
                + " USING(order_id) JOIN products p USING(product_id) WHERE run_id=?",
            run);
    boolean visible =
        "reviewer".equals(user.getClaimAsString("role"))
            ? !"draft".equals(row.get("status"))
            : user.getSubject().equals(row.get("owner"));
    if (!visible) throw new ResponseStatusException(NOT_FOUND);
    row.put(
        "events",
        db.queryForList(
            "SELECT seq,stage,created_at AS at FROM audit_events WHERE run_id=? ORDER BY seq",
            run));
    return row;
  }

  @Transactional
  public Map<String, Object> advance(Jwt user, String run, String target) {
    boolean confirm = "submitted".equals(target);
    require(user, confirm ? "customer" : "reviewer");
    var row = one("SELECT * FROM refund_requests WHERE run_id=? FOR UPDATE", run);
    detail(user, run);
    if (!confirm && user.getSubject().equals(row.get("owner")))
      throw new ResponseStatusException(FORBIDDEN);
    String status = (String) row.get("status");
    if (target.equals(status) || (confirm && !"draft".equals(status))) return detail(user, run);
    if (!(confirm ? "draft" : "submitted").equals(status))
      throw new ResponseStatusException(CONFLICT, "工单已被处理");
    if (confirm) {
      var order =
          one(
              "SELECT order_status FROM orders WHERE order_id=? AND user_id=? FOR UPDATE",
              row.get("order_id"),
              user.getSubject());
      if (!"Delivered".equals(order.get("order_status")))
        throw new ResponseStatusException(CONFLICT, "订单状态已变更");
    }
    db.update("UPDATE refund_requests SET status=? WHERE run_id=?", target, run);
    audit(run, target, user);
    return detail(user, run);
  }

  Map<String, Object> workspace(Jwt user) {
    String role = user.getClaimAsString("role");
    var cases =
        db.queryForList(
            "SELECT * FROM refund_requests WHERE (owner=? AND ?='customer') OR (status<>'draft' AND"
                + " ?='reviewer') ORDER BY created_at DESC,run_id LIMIT 100",
            user.getSubject(),
            role,
            role);
    return Map.of("role", role, "subject", user.getSubject(), "cases", cases);
  }

  Map<String, Object> sales(Jwt actor, String dimension) {
    require(actor, "reviewer");
    String column =
        switch (dimension) {
          case "category" -> "p.category";
          case "status" -> "o.order_status";
          default ->
              throw new org.springframework.web.server.ResponseStatusException(
                  org.springframework.http.HttpStatus.BAD_REQUEST, "Unknown dimension");
        };
    var rows =
        db.queryForList(
            "SELECT "
                + column
                + " AS segment,MIN(o.order_id) AS example_order_id,COUNT(*) AS"
                + " orders_count,SUM(o.amount) AS gross_order_amount FROM orders o JOIN products p"
                + " USING(product_id) GROUP BY "
                + column
                + " ORDER BY gross_order_amount DESC,segment");
    return Map.of(
        "dimension",
        dimension,
        "metric",
        "gross_order_amount",
        "includes_cancelled",
        true,
        "rows",
        rows);
  }
}
