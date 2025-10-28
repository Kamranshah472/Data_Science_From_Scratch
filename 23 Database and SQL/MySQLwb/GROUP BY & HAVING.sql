SELECT LENGTH(name) AS name_length,
       MIN(user_id) AS min_user_id,
       COUNT(*) AS num_users
FROM users
GROUP BY LENGTH(name);
