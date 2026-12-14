import org.jlleitschuh.gradle.ktlint.reporter.ReporterType

plugins {
    kotlin("jvm") version "2.5.0"
    application
    id("com.gradleup.shadow") version "9.6.1"
    kotlin("plugin.serialization") version "2.5.0"
    id("org.jlleitschuh.gradle.ktlint") version "14.2.0"
    id("io.gitlab.arturbosch.detekt") version "1.23.8"
}

detekt {
    buildUponDefaultConfig = true
    config.setFrom(files("config/detekt.yml"))
}

group = "com.graphrag"
version = "0.0.1"

val jgraphtVersion = "1.5.3"
val parquetVersion = "1.13.1"
val networkAnalysisVersion = "1.3.0"
val smileVersion = "4.4.2"
val langchain4jVersion = "1.24.1"
val jacksonVersion = "3.3.0"

application {
    val requestedMain =
        if (project.hasProperty("mainClass")) {
            project.property("mainClass") as String
        } else {
            null
        }
    // Arrow 18 uses Netty's Unsafe-backed direct buffers, opt-in on JDK 25.
    applicationDefaultJvmArgs = listOf("--add-opens=java.base/java.nio=ALL-UNNAMED", "-Dio.netty.noUnsafe=false")
    mainClass.set(requestedMain ?: "com.microsoft.graphrag.cli.GraphRagCliKt")
}

repositories {
    mavenCentral()
    gradlePluginPortal()
}

dependencies {
    implementation("ch.qos.logback:logback-classic:1.6.8")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.13.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.11.0")
    implementation("io.github.oshai:kotlin-logging-jvm:8.0.7")
    implementation("tools.jackson.module:jackson-module-kotlin:$jacksonVersion")
    implementation("org.jgrapht:jgrapht-core:$jgraphtVersion")
    implementation("org.apache.commons:commons-math3:3.6.1")
    implementation("blue.strategic.parquet:parquet-floor:2.5")
    implementation("nl.cwts:networkanalysis:$networkAnalysisVersion")
    implementation("com.github.haifengl:smile-base:$smileVersion")

    implementation("info.picocli:picocli:4.7.7")

    // LangChain4j dependencies
    implementation("dev.langchain4j:langchain4j:$langchain4jVersion")
    implementation("dev.langchain4j:langchain4j-open-ai:$langchain4jVersion")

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
    testImplementation("io.mockk:mockk:1.14.13")
}

tasks {
    withType<Test> {
        jvmArgs(application.applicationDefaultJvmArgs)
        jvmArgs("-XX:+EnableDynamicAgentLoading")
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
