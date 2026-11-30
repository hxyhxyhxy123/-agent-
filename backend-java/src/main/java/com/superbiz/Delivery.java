package com.superbiz;

import java.util.*;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.data.redis.connection.stream.*;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.stereotype.Component;
import org.springframework.transaction.support.TransactionTemplate;

@Component
@ConditionalOnProperty(name = "commerce.redis", havingValue = "true")
class Delivery {
  static final String STREAM = "superbiz:events:v1";
  final JdbcTemplate db;
  final StringRedisTemplate redis;
  final TransactionTemplate tx;

  Delivery(JdbcTemplate db, StringRedisTemplate redis, TransactionTemplate tx) {
    this.db = db;
    this.redis = redis;
    this.tx = tx;
  }

  @Scheduled(fixedDelay = 1000)
  void publish() {
    // If the process exits after XADD, the same event_id will be delivered again.
    for (var row :
        db.queryForList(
            "SELECT seq,event_id,run_id,stage FROM audit_events WHERE published=0 ORDER BY seq"
                + " LIMIT 64")) {
      redis
          .opsForStream()
          .add(
              STREAM,
              Map.of(
                  "event_id",
                  row.get("event_id").toString(),
                  "run_id",
                  row.get("run_id").toString(),
                  "stage",
                  row.get("stage").toString()));
      db.update("UPDATE audit_events SET published=1 WHERE seq=?", row.get("seq"));
    }
  }

  @Scheduled(fixedDelay = 1000)
  void consume() {
    tx.executeWithoutResult(
        status -> {
          String cursor =
              db.queryForObject(
                  "SELECT last_id FROM stream_offsets WHERE consumer='notifications' FOR UPDATE",
                  String.class);
          var messages =
              redis
                  .opsForStream()
                  .read(
                      StreamReadOptions.empty().count(64),
                      StreamOffset.create(STREAM, ReadOffset.from(cursor)));
          if (messages == null || messages.isEmpty()) return;
          for (var message : messages) {
            var body = message.getValue();
            Integer count =
                db.queryForObject(
                    "SELECT COUNT(*) FROM notifications WHERE event_id=?",
                    Integer.class,
                    body.get("event_id"));
            if (count == 0)
              db.update(
                  "INSERT INTO notifications(event_id,run_id,stage) VALUES(?,?,?)",
                  body.get("event_id"),
                  body.get("run_id"),
                  body.get("stage"));
          }
          db.update(
              "UPDATE stream_offsets SET last_id=? WHERE consumer='notifications'",
              messages.getLast().getId().getValue());
        });
  }
}
