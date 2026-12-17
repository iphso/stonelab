FROM node:20-bookworm-slim

WORKDIR /workspace

COPY package.json .
RUN npm install

COPY tsconfig.json vite.config.ts vitest.config.ts .
COPY src/ src/
COPY test/ test/
COPY bench/ bench/

CMD ["npm", "run", "test"]
