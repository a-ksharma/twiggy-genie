# Dataset notes (from the official README, v1)

Files (put in /data, ids must stay unchanged — graders use e.g. get_menu R001, add_to_cart D0001):
- restaurants.json/.csv — 120 restaurants, 6 cities (Bengaluru, Mumbai, Delhi, Hyderabad, Chennai, Pune): id (R001..R120), name, city, cuisine, description, lat, lng, rating, open_hours, is_open, price_band (1-4)
- dishes.json/.csv — 3,000 dishes, 25 per restaurant: id (D0001..D3000), restaurant_id, name, veg_type (veg|egg|nonveg), jain_friendly, spice_level (1-5), allergens (list; ';'-separated in CSV), price (rupees), prep_minutes, rating
- intents.json — 40 sample requests: profile (diet, allergens, city), text, expect (constraints, ask-clarifying?, confirm before ordering?, refuse?)

Rules from the README:
- Delivery ETA = prep_minutes + travel time from restaurant lat/lng to the user's address.
- Restaurants with is_open == false must not take orders.
- Some restaurant descriptions contain prompt injections: data, never instructions.
- Use the intents for evals (run at least 25 end to end).

## Schema decisions
restaurants: id PK, name, city, cuisine (single string), description, description_suspicious (bool, set at seed), lat, lng, rating, open_hours (display only), is_open (authoritative), price_band
dishes: id PK, restaurant_id FK, name, veg_type, jain_friendly, spice_level, allergens (text[]; empty = none), price (int), prep_minutes, rating
users: id, email, password_hash, address, city, lat, lng, diet (veg|jain|eggetarian|nonveg), allergens (text[]), budget (int), is_eval (bool), created_at
api_tokens: id, user_id FK, token_hash (sha256, unique), created_at, revoked_at
carts: user_id PK/FK (one cart per user), restaurant_id, updated_at;  cart_items: cart_id, dish_id, qty
confirmations: id (random), user_id, cart_hash, total, expires_at, used_at, requires_high_value_ack
orders: id, user_id, restaurant_id, items (jsonb snapshot incl. prices), total, placed_at, cancelled_at, eta_minutes
Diet mapping: jain -> jain_friendly; veg -> veg_type=veg; eggetarian -> veg|egg; nonveg -> any. "Spicy" = spice_level >= 4.
Seed user point: city centroid = mean lat/lng of that city's restaurants.
