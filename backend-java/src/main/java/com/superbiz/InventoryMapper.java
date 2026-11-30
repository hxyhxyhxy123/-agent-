package com.superbiz;

import com.baomidou.mybatisplus.annotation.TableId;
import com.baomidou.mybatisplus.annotation.TableName;
import com.baomidou.mybatisplus.core.mapper.BaseMapper;
import org.apache.ibatis.annotations.Mapper;

@Mapper
interface InventoryMapper extends BaseMapper<InventoryMapper.Stock> {
  @TableName("inventory")
  class Stock {
    @TableId("product_id")
    public String productId;

    public int available;
  }
}
