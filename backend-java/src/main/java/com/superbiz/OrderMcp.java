package com.superbiz;

import static org.springframework.http.HttpStatus.*;

import com.fasterxml.jackson.databind.ObjectMapper;
import io.modelcontextprotocol.common.McpTransportContext;
import io.modelcontextprotocol.json.jackson.JacksonMcpJsonMapper;
import io.modelcontextprotocol.server.transport.WebMvcStreamableServerTransportProvider;
import java.util.Map;
import java.util.UUID;
import org.springaicommunity.mcp.annotation.McpTool;
import org.springaicommunity.mcp.context.McpSyncRequestContext;
import org.springframework.ai.mcp.server.common.autoconfigure.properties.McpServerStreamableHttpProperties;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.context.annotation.Bean;
import org.springframework.security.oauth2.jwt.Jwt;
import org.springframework.security.oauth2.server.resource.authentication.JwtAuthenticationToken;
import org.springframework.stereotype.Component;
import org.springframework.web.server.ResponseStatusException;

@Component
class OrderMcp {
  private final Commerce commerce;

  OrderMcp(Commerce commerce) {
    this.commerce = commerce;
  }

  @Bean
  WebMvcStreamableServerTransportProvider commerceTransport(
      @Qualifier("mcpServerObjectMapper") ObjectMapper mapper,
      McpServerStreamableHttpProperties properties) {
    return WebMvcStreamableServerTransportProvider.builder()
        .jsonMapper(new JacksonMcpJsonMapper(mapper))
        .mcpEndpoint(properties.getMcpEndpoint())
        .keepAliveInterval(properties.getKeepAliveInterval())
        .disallowDelete(properties.isDisallowDelete())
        .contextExtractor(
            request ->
                request
                    .principal()
                    .filter(JwtAuthenticationToken.class::isInstance)
                    .map(JwtAuthenticationToken.class::cast)
                    .map(auth -> McpTransportContext.create(Map.of("actor", auth.getToken())))
                    .orElse(McpTransportContext.EMPTY))
        .build();
  }

  private Jwt actor(McpSyncRequestContext context) {
    if (context.transportContext().get("actor") instanceof Jwt jwt) return jwt;
    throw new ResponseStatusException(UNAUTHORIZED);
  }

  @McpTool(
      name = "getOrder",
      description = "Read the order visible to the caller authenticated on this HTTP request.")
  public Map<String, Object> getOrder(McpSyncRequestContext context, String orderId) {
    return commerce.order(actor(context), orderId);
  }

  @McpTool(
      name = "checkRefundEligibility",
      description = "Check whether the authenticated customer may open a return on this order.")
  public Map<String, Object> checkRefundEligibility(McpSyncRequestContext context, String orderId) {
    return commerce.eligibility(actor(context), orderId);
  }

  @McpTool(
      name = "createRefundRequest",
      description =
          "Open a draft for the authenticated customer. Retry with the same request UUID. Customer"
              + " confirmation and reviewer approval are separate steps.")
  public Map<String, Object> createRefundRequest(
      McpSyncRequestContext context, String orderId, String reason, String requestId) {
    if (orderId == null
        || orderId.isBlank()
        || orderId.length() > 80
        || !("quality".equals(reason) || "unwanted".equals(reason)))
      throw new ResponseStatusException(BAD_REQUEST);
    UUID key = UUID.fromString(requestId);
    return commerce.prepare(actor(context), orderId, reason, key.toString());
  }
}
