import io.gitlab.arturbosch.detekt.Detekt
import org.jlleitschuh.gradle.ktlint.reporter.ReporterType
import java.io.File

plugins {
    kotlin("jvm") version "2.5.0"
    application
    id("com.gradleup.shadow") version "9.6.1"
    kotlin("plugin.serialization") version "2.4.21"
    id("org.jlleitschuh.gradle.ktlint") version "14.2.0"
    id("io.gitlab.arturbosch.detekt") version "1.23.8"
}

detekt {
    buildUponDefaultConfig = true
    config.setFrom(files("config/detekt.yml"))
}

// Detekt 1.x accepts JVM targets through 22. Analyze against the minimum supported JDK.
tasks.withType<Detekt>().configureEach {
    jvmTarget = "21"
}

group = "com.graphrag"
version = "0.0.1"

val ktorVersion = "3.6.2"
val koinVersion = "4.2.2"
val javafxVersion = "21.0.5"
val jgraphtVersion = "1.5.3"
val parquetVersion = "1.13.1"
val networkAnalysisVersion = "1.3.0"
val smileVersion = "4.4.2"
val langchain4jVersion = "1.24.1"
val jacksonVersion = "3.3.0"
val osName = System.getProperty("os.name").lowercase()
val archName = System.getProperty("os.arch").lowercase()
val javafxPlatform =
    when {
        osName.contains("mac") && archName.contains("aarch64") -> "mac-aarch64"
        osName.contains("mac") -> "mac"
        osName.contains("win") && archName.contains("aarch64") -> "win-aarch64"
        osName.contains("win") -> "win"
        archName.contains("aarch64") || archName.contains("arm64") -> "linux-aarch64"
        else -> "linux"
    }

application {
    val requestedMain =
        if (project.hasProperty("mainClass")) {
            project.property("mainClass") as String
        } else {
            null
        }
    applicationDefaultJvmArgs = listOf("--add-opens=java.base/java.nio=ALL-UNNAMED")
    mainClass.set(requestedMain ?: "com.microsoft.graphrag.cli.GraphRagCliKt")
}

repositories {
    mavenCentral()
    gradlePluginPortal()
}

dependencies {
    implementation(platform("io.ktor:ktor-bom:$ktorVersion"))
    implementation("io.ktor:ktor-server-core")
    implementation("io.ktor:ktor-server-netty")
    implementation("io.ktor:ktor-server-content-negotiation")
    implementation("io.ktor:ktor-serialization-kotlinx-json")
    implementation("io.ktor:ktor-server-swagger")
    implementation("io.ktor:ktor-server-cors")
    implementation("ch.qos.logback:logback-classic:1.6.8")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.13.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.11.0")
    implementation("io.github.oshai:kotlin-logging-jvm:8.0.7")
    implementation("com.auth0:java-jwt:4.6.2")
    implementation("tools.jackson.module:jackson-module-kotlin:$jacksonVersion")
    implementation("org.jgrapht:jgrapht-core:$jgraphtVersion")
    implementation("org.apache.commons:commons-math3:3.6.1")
    implementation("blue.strategic.parquet:parquet-floor:2.5")
    implementation("nl.cwts:networkanalysis:$networkAnalysisVersion")
    implementation("com.github.haifengl:smile-base:$smileVersion")
    implementation("com.github.haifengl:smile-core:$smileVersion")

    // Koin for Ktor
    implementation("io.insert-koin:koin-ktor:$koinVersion")
    implementation("io.insert-koin:koin-core:$koinVersion")
    implementation("io.insert-koin:koin-logger-slf4j:$koinVersion")
    implementation("info.picocli:picocli:4.7.7")

    // LangChain4j dependencies
    implementation("dev.langchain4j:langchain4j:$langchain4jVersion")
    implementation("dev.langchain4j:langchain4j-open-ai:$langchain4jVersion")
    implementation("dev.langchain4j:langchain4j-ollama:$langchain4jVersion")

    implementation("org.openjfx:javafx-base:$javafxVersion:$javafxPlatform")
    implementation("org.openjfx:javafx-graphics:$javafxVersion:$javafxPlatform")
    implementation("org.openjfx:javafx-controls:$javafxVersion:$javafxPlatform")

    implementation("com.azure:azure-identity:1.19.0")
    implementation("com.azure:azure-cosmos:4.80.0")
    implementation("com.azure:azure-storage-blob:12.37.2")
    implementation("org.lance:lance-core:14.0.2")
    implementation("org.apache.arrow:arrow-vector:18.3.0")
    implementation("org.apache.arrow:arrow-memory-netty:18.3.0")

    // JTokkit
    implementation("com.knuddels:jtokkit:1.1.0")

    implementation("tools.jackson.dataformat:jackson-dataformat-yaml:$jacksonVersion")

    testImplementation("org.jetbrains.kotlin:kotlin-test-junit:2.5.0")
    testImplementation("io.mockk:mockk:1.14.12")
}

tasks {
    withType<Test> {
        jvmArgs("-XX:+EnableDynamicAgentLoading", "--add-opens=java.base/java.nio=ALL-UNNAMED")
        testLogging {
            events("passed", "skipped", "failed", "standardOut", "standardError")
            showStandardStreams = true
        }
    }

    val execute by registering(JavaExec::class) {
        group = "application"
        jvmArgs(application.applicationDefaultJvmArgs)
        mainClass.set(
            if (project.hasProperty("mainClass")) {
                project.property("mainClass") as String
            } else {
                application.mainClass.get()
            },
        )
        classpath = sourceSets.main.get().runtimeClasspath
    }
}

// Configure JavaFX runtime options for the run/execute tasks to avoid module warnings and missing modules.
tasks.withType<JavaExec>().configureEach {
    doFirst {
        val javafxJars =
            configurations.runtimeClasspath
                .get()
                .filter { it.name.startsWith("javafx-") }
                .files
        if (javafxJars.isNotEmpty()) {
            jvmArgs(
                "--module-path",
                javafxJars.joinToString(File.pathSeparator),
                "--add-modules",
                "javafx.controls,javafx.graphics",
            )
        }
    }
}

ktlint {
    version.set("1.8.0")
    verbose.set(true)
    outputToConsole.set(true)
    coloredOutput.set(true)
    reporters {
        reporter(ReporterType.CHECKSTYLE)
        reporter(ReporterType.JSON)
        reporter(ReporterType.HTML)
    }
    filter {
        exclude("**/style-violations.kt")
    }
}
