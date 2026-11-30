FROM maven:3.9-eclipse-temurin-21 AS build
WORKDIR /src
COPY pom.xml .
COPY src src
RUN mvn -B -q -DskipTests package
FROM eclipse-temurin:21-jre
WORKDIR /app
COPY --from=build /src/target/commerce-3.0.0.jar /app/commerce.jar
USER 10001
ENTRYPOINT ["java","-jar","/app/commerce.jar"]
