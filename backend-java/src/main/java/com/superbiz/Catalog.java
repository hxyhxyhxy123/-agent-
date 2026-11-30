package com.superbiz;

import static org.springframework.http.HttpStatus.*;

import java.time.Duration;
import java.util.*;
import org.springframework.ai.tool.annotation.Tool;
import org.springframework.ai.tool.annotation.ToolParam;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.dao.DataAccessException;
import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Service;
import org.springframework.web.server.ResponseStatusException;

@Service
public class Catalog {
  final Commerce commerce;
  final StringRedisTemplate redis;
  final boolean cache;
  final InventoryMapper inventory;

  Catalog(
      Commerce commerce,
      InventoryMapper inventory,
      StringRedisTemplate redis,
      @Value("${commerce.redis}") boolean cache) {
    this.inventory = inventory;
    this.commerce = commerce;
    this.redis = redis;
    this.cache = cache;
  }

  @Tool(
      description =
          "Search the public product catalogue by a literal product name or category. Returns at"
              + " most 25 matches.")
  public List<Map<String, Object>> searchProducts(
      @ToolParam(description = "Product name or category, up to 80 characters") String query) {
    if (query == null || query.length() > 80) throw new ResponseStatusException(BAD_REQUEST);
    String pattern = "%" + query.replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%";
    return commerce.db.queryForList(
        "SELECT product_id,product_name,category FROM products WHERE product_name LIKE ? ESCAPE '!'"
            + " OR category LIKE ? ESCAPE '!' ORDER BY product_id LIMIT 25",
        pattern,
        pattern);
  }

  @Tool(description = "Check indicative stock for a product. Cached for up to 15 seconds.")
  public Map<String, Object> checkInventory(
      @ToolParam(description = "Exact product identifier") String productId) {
    if (productId == null || productId.length() > 64)
      throw new ResponseStatusException(BAD_REQUEST);
    String key = "superbiz:stock:v1:" + productId;
    if (cache) {
      try {
        String value = redis.opsForValue().get(key);
        if (value != null)
          return Map.of("product_id", productId, "available", Integer.parseInt(value));
      } catch (DataAccessException | NumberFormatException ignored) {
        /* Read from authoritative stock. */
      }
    }
    var item = inventory.selectById(productId);
    if (item == null) throw new ResponseStatusException(NOT_FOUND);
    Map<String, Object> stock = Map.of("product_id", productId, "available", item.available);
    if (cache) {
      try {
        redis.opsForValue().set(key, stock.get("available").toString(), Duration.ofSeconds(15));
      } catch (DataAccessException ignored) {
        /* Cache is optional for this read. */
      }
    }
    return stock;
  }
}
