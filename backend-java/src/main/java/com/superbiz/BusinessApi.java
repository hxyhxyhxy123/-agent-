package com.superbiz;

import jakarta.validation.Valid;
import jakarta.validation.constraints.*;
import java.util.*;
import org.springframework.ai.tool.ToolCallbackProvider;
import org.springframework.ai.tool.method.MethodToolCallbackProvider;
import org.springframework.context.annotation.Bean;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.security.oauth2.jwt.Jwt;
import org.springframework.validation.annotation.Validated;
import org.springframework.web.bind.annotation.*;

@RestController
@RequestMapping("/api/v1")
@Validated
class BusinessApi {
  record OrderId(@NotBlank @Size(max = 80) String order_id) {}

  record Draft(
      @NotBlank @Size(max = 80) String order_id,
      @NotNull @Pattern(regexp = "quality|unwanted") String reason) {}

  record Review(@NotNull @Pattern(regexp = "approved|rejected") String decision) {}

  private final Commerce commerce;
  private final Catalog catalog;

  BusinessApi(Commerce commerce, Catalog catalog) {
    this.commerce = commerce;
    this.catalog = catalog;
  }

  @Bean
  ToolCallbackProvider catalogTools(Catalog catalog) {
    return MethodToolCallbackProvider.builder().toolObjects(catalog).build();
  }

  @ExceptionHandler(org.springframework.dao.ConcurrencyFailureException.class)
  @ResponseStatus(org.springframework.http.HttpStatus.SERVICE_UNAVAILABLE)
  void concurrentTransaction() {}

  @ExceptionHandler(org.springframework.dao.DuplicateKeyException.class)
  @ResponseStatus(org.springframework.http.HttpStatus.CONFLICT)
  void duplicateRequest() {}

  @GetMapping("/orders/{id}")
  Object order(@AuthenticationPrincipal Jwt actor, @PathVariable String id) {
    return commerce.order(actor, id);
  }

  @GetMapping("/users/{id}/orders")
  Object orders(@AuthenticationPrincipal Jwt actor, @PathVariable String id) {
    return commerce.orders(actor, id);
  }

  @GetMapping("/products/search")
  Object search(@RequestParam(defaultValue = "") String query) {
    return catalog.searchProducts(query);
  }

  @GetMapping("/inventory/{id}")
  Object stock(@PathVariable String id) {
    return catalog.checkInventory(id);
  }

  @PostMapping("/refunds/eligibility")
  Object eligibility(@AuthenticationPrincipal Jwt actor, @Valid @RequestBody OrderId body) {
    return commerce.eligibility(actor, body.order_id());
  }

  @PostMapping("/refunds")
  Object prepare(
      @AuthenticationPrincipal Jwt actor,
      @RequestHeader("Idempotency-Key") @NotBlank @Size(max = 96) String key,
      @Valid @RequestBody Draft body) {
    return commerce.prepare(actor, body.order_id(), body.reason(), key);
  }

  @GetMapping("/workspace")
  Object workspace(@AuthenticationPrincipal Jwt actor) {
    return commerce.workspace(actor);
  }

  @GetMapping("/refunds/{run}")
  Object detail(@AuthenticationPrincipal Jwt actor, @PathVariable String run) {
    return commerce.detail(actor, run);
  }

  @PostMapping("/refunds/{run}/confirm")
  Object confirm(@AuthenticationPrincipal Jwt actor, @PathVariable String run) {
    return commerce.advance(actor, run, "submitted");
  }

  @PostMapping("/refunds/{run}/review")
  Object review(
      @AuthenticationPrincipal Jwt actor,
      @PathVariable String run,
      @Valid @RequestBody Review body) {
    return commerce.advance(actor, run, body.decision());
  }

  @GetMapping("/analytics/sales")
  Object sales(
      @AuthenticationPrincipal Jwt actor,
      @RequestParam(defaultValue = "category") String dimension) {
    return commerce.sales(actor, dimension);
  }
}
