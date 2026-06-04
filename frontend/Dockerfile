# Build stage
FROM node:20-alpine AS builder

WORKDIR /app

# Copy package.json and install dependencies
COPY package.json package-lock.json* ./
RUN npm install

# Copy all source files and build the React app
COPY . .
RUN npm run build

# Production serve stage using Nginx
FROM nginx:alpine

# Copy built React files from the builder stage
COPY --from=builder /app/dist /usr/share/nginx/html

# Optional: Add custom nginx configuration for client-side routing (React Router)
# RUN rm /etc/nginx/conf.d/default.conf
# COPY nginx.conf /etc/nginx/conf.d

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
