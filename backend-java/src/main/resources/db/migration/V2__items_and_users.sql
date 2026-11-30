CREATE TABLE commerce_users (user_id VARCHAR(80) PRIMARY KEY);
CREATE TABLE order_items (order_id VARCHAR(80) NOT NULL REFERENCES orders(order_id), product_id VARCHAR(64) NOT NULL REFERENCES products(product_id), quantity INT NOT NULL, line_amount DECIMAL(16,2) NOT NULL, PRIMARY KEY(order_id,product_id));
