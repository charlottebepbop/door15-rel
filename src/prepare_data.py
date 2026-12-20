"""Build the linked tables TabPFN-Rel reads from the raw public Olist CSVs.

No joins into one table happen here. Each output keeps its own grain and foreign keys.
Only timestamps that exist at purchase time sit in feature tables. Delivery outcomes
live in their own `deliveries` table with delivered_ts as the time column, so the
library can only use outcomes that were already known at each prediction time.
"""
import sys
from pathlib import Path
import pandas as pd

raw = Path(sys.argv[1]); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
ts = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
      "order_delivered_customer_date", "order_estimated_delivery_date"]
orders = pd.read_csv(raw / "olist_orders_dataset.csv", parse_dates=ts)
items = pd.read_csv(raw / "olist_order_items_dataset.csv")
pay = pd.read_csv(raw / "olist_order_payments_dataset.csv")
cust = pd.read_csv(raw / "olist_customers_dataset.csv")
sellers = pd.read_csv(raw / "olist_sellers_dataset.csv")
products = pd.read_csv(raw / "olist_products_dataset.csv")

pt = orders.set_index("order_id")["order_purchase_timestamp"]

# orders: only fields known when the order is placed
o = orders[["order_id", "customer_id", "order_purchase_timestamp", "order_estimated_delivery_date"]].copy()
o["promised_days"] = (o.order_estimated_delivery_date - o.order_purchase_timestamp).dt.total_seconds() / 86400
o["purchase_hour"] = o.order_purchase_timestamp.dt.hour
o["purchase_dow"] = o.order_purchase_timestamp.dt.dayofweek
o.drop(columns="order_estimated_delivery_date").to_csv(out / "orders.csv", index=False)

# order_items / payments: add the purchase timestamp so the library can censor by time
i = items.copy(); i["purchase_ts"] = i.order_id.map(pt)
i["shipping_limit_days"] = (pd.to_datetime(i.shipping_limit_date) - i.purchase_ts).dt.total_seconds() / 86400
i.drop(columns="shipping_limit_date").to_csv(out / "order_items.csv", index=False)
p = pay.copy(); p["purchase_ts"] = p.order_id.map(pt)
p.to_csv(out / "order_payments.csv", index=False)

# customers -> people (customer_unique_id repeats across orders)
cust[["customer_id", "customer_unique_id", "customer_state", "customer_city"]].to_csv(out / "customers.csv", index=False)
cust[["customer_unique_id"]].drop_duplicates().to_csv(out / "people.csv", index=False)
sellers[["seller_id", "seller_state", "seller_city"]].to_csv(out / "sellers.csv", index=False)
products[["product_id", "product_category_name", "product_weight_g", "product_length_cm",
          "product_height_cm", "product_width_cm", "product_photos_qty"]].to_csv(out / "products.csv", index=False)
pd.read_csv(raw / "product_category_name_translation.csv").to_csv(out / "product_category.csv", index=False)

# deliveries: one row per (delivered order, seller). The time column is the delivery time.
d = orders[(orders.order_status == "delivered") & orders.order_delivered_customer_date.notna()]
d = d[["order_id", "order_delivered_customer_date", "order_estimated_delivery_date"]]
d = d.merge(items[["order_id", "seller_id"]].drop_duplicates(), on="order_id", how="inner")
d["delivered_ts"] = d.order_delivered_customer_date
d["late"] = (d.order_delivered_customer_date > d.order_estimated_delivery_date).astype(int)
d["delay_days"] = (d.order_delivered_customer_date - d.order_estimated_delivery_date).dt.total_seconds() / 86400
d[["order_id", "seller_id", "delivered_ts", "late", "delay_days"]].to_csv(out / "deliveries.csv", index=False)
for f in sorted(out.glob("*.csv")):
    print(f.name, len(pd.read_csv(f)))
