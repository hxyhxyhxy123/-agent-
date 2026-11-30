package com.superbiz;

import com.alibaba.cloud.ai.graph.agent.ReactAgent;
import com.alibaba.cloud.ai.graph.agent.hook.modelcalllimit.ModelCallLimitHook;
import jakarta.validation.Valid;
import jakarta.validation.constraints.*;
import java.util.Map;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.openai.*;
import org.springframework.ai.openai.api.OpenAiApi;
import org.springframework.ai.tool.annotation.Tool;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.security.core.annotation.AuthenticationPrincipal;
import org.springframework.security.oauth2.jwt.Jwt;
import org.springframework.web.bind.annotation.*;

@RestController
@ConditionalOnProperty(name = "commerce.model.enabled", havingValue = "true")
class OrderAssistant {
  record Question(@NotBlank @Size(max = 1600) String question) {}

  final ChatModel model;
  final Commerce commerce;

  OrderAssistant(
      Commerce commerce,
      @Value("${commerce.model.key}") String key,
      @Value("${commerce.model.url}") String url,
      @Value("${commerce.model.name}") String name) {
    this.commerce = commerce;
    this.model =
        OpenAiChatModel.builder()
            .openAiApi(OpenAiApi.builder().baseUrl(url).apiKey(key).build())
            .defaultOptions(OpenAiChatOptions.builder().model(name).temperature(0.0).build())
            .build();
  }

  static class ScopedOrder {
    final Commerce commerce;
    final Jwt actor;

    ScopedOrder(Commerce commerce, Jwt actor) {
      this.commerce = commerce;
      this.actor = actor;
    }

    @Tool(description = "Read a single order belonging to the authenticated customer.")
    public Map<String, Object> lookupOrder(String orderId) {
      return commerce.order(actor, orderId);
    }
  }

  @PostMapping("/api/v1/agent/order")
  Object ask(@AuthenticationPrincipal Jwt actor, @Valid @RequestBody Question input)
      throws Exception {
    var agent =
        ReactAgent.builder()
            .name("order_assistant")
            .hooks(ModelCallLimitHook.builder().runLimit(4).build())
            .model(model)
            .instruction("查询订单必须调用 lookupOrder。只根据工具结果回答，查不到时请用户核对订单号。")
            .methodTools(new ScopedOrder(commerce, actor))
            .build();
    return Map.of("answer", agent.call(input.question()).getText());
  }
}
