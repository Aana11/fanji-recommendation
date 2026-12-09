# Placed in /etc/nginx/bangumi-recommendation/70-rec-lab.inc (HTTPS server {} context).
# Uses ^~ /recommend/v3/ prefix to take strict precedence over fallback /recommend/ 404.
location ~ ^/recommend/v3/(health|status|models|presets|catalog/search|catalog/continuations|similar|feedback/stats|users/modes|users/index/status)$ {
    limit_req zone=fanji_rec_lab_read burst=20 nodelay;
    limit_req_status 429;
    limit_conn fanji_rec_lab_conn 8;
    limit_conn_status 503;
    proxy_pass http://127.0.0.1:8088;
    proxy_http_version 1.1;
    proxy_connect_timeout 2s;
    proxy_read_timeout 15s;
    proxy_send_timeout 10s;
    proxy_set_header Authorization "";
    proxy_set_header Cookie "";
    proxy_set_header X-Forwarded-For "";
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header Origin $http_origin;
    proxy_set_header Accept-Encoding $http_accept_encoding;
    access_log off;
    error_log /dev/null crit;
}

location ~ ^/recommend/v3/users/(profile|profile/update|compare|similar)$ {
    limit_req zone=fanji_rec_lab_infer burst=12 nodelay;
    limit_req_status 429;
    limit_conn fanji_rec_lab_conn 6;
    limit_conn_status 503;
    client_max_body_size 2m;
    proxy_pass http://127.0.0.1:8088;
    proxy_http_version 1.1;
    proxy_connect_timeout 2s;
    proxy_read_timeout 25s;
    proxy_send_timeout 10s;
    proxy_request_buffering off;
    proxy_buffering off;
    proxy_set_header Authorization "";
    proxy_set_header Cookie "";
    proxy_set_header X-Forwarded-For "";
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header Origin $http_origin;
    proxy_set_header Accept-Encoding $http_accept_encoding;
    access_log off;
    error_log /dev/null crit;
}

location ~ ^/recommend/v3/(recommend|compare|blind|feedback)$ {
    limit_req zone=fanji_rec_lab_infer burst=12 nodelay;
    limit_req_status 429;
    limit_conn fanji_rec_lab_conn 6;
    limit_conn_status 503;
    client_max_body_size 64k;
    proxy_pass http://127.0.0.1:8088;
    proxy_http_version 1.1;
    proxy_connect_timeout 2s;
    proxy_read_timeout 25s;
    proxy_send_timeout 10s;
    proxy_request_buffering off;
    proxy_buffering off;
    proxy_set_header Authorization "";
    proxy_set_header Cookie "";
    proxy_set_header X-Forwarded-For "";
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header Origin $http_origin;
    proxy_set_header Accept-Encoding $http_accept_encoding;
    access_log off;
    error_log /dev/null crit;
}
