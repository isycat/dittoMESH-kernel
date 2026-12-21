plugins {
    kotlin("jvm") version "2.1.20"
    `maven-publish`
}

group = "com.isycat"
version = providers.gradleProperty("publishVersion").orElse("0.1.0-SNAPSHOT").get()

repositories {
    mavenCentral()
}

java {
    withSourcesJar()
    toolchain {
        languageVersion.set(JavaLanguageVersion.of(21))
    }
}

val nativesDirProp = providers.gradleProperty("nativesDir")

tasks.named<ProcessResources>("processResources") {
    val includeHeader = file("../../include/dittomesh.h")
    if (includeHeader.isFile) {
        from(includeHeader) { into("include") }
    }
    val nativeDef = file("../kotlin-native/dittomesh.def")
    if (nativeDef.isFile) {
        from(nativeDef) { into("native") }
    }
    val nativesPath = nativesDirProp.orNull
    if (!nativesPath.isNullOrBlank()) {
        val dir = file(nativesPath)
        if (dir.isDirectory) {
            from(dir) { into("natives") }
        }
    }
}

tasks.withType<JavaCompile> {
    options.compilerArgs.add("--enable-preview")
}

tasks.withType<Test> {
    jvmArgs("--enable-preview", "--enable-native-access=ALL-UNNAMED")
}

publishing {
    publications {
        create<MavenPublication>("maven") {
            from(components["java"])
            pom {
                name.set("dittoMESH-kernel")
                description.set("Zero-copy Java 21+ FFM / Kotlin JVM bindings and native binaries for dittoMESH-kernel")
                url.set("https://github.com/isycat/dittoMESH-kernel")
                licenses {
                    license {
                        name.set("AGPL-3.0-only")
                        url.set("https://www.gnu.org/licenses/agpl-3.0.en.html")
                    }
                }
                developers {
                    developer {
                        id.set("isycat")
                        name.set("isycat")
                    }
                }
                scm {
                    url.set("https://github.com/isycat/dittoMESH-kernel")
                    connection.set("scm:git:https://github.com/isycat/dittoMESH-kernel.git")
                    developerConnection.set("scm:git:ssh://git@github.com/isycat/dittoMESH-kernel.git")
                }
            }
        }
    }
    repositories {
        fun isycat(id: String, address: String) = maven {
            name = id
            url = uri(address)
            credentials(HttpHeaderCredentials::class) {
                name = "Authorization"
                value = "Bearer " + (System.getenv("ISYCAT_REPO_MASTER_TOKEN") ?: "")
            }
            authentication { create<HttpHeaderAuthentication>("header") }
        }
        isycat("Isycat", "https://repo.isycat.com")
        isycat("IsycatPrivate", "https://repo.isycat.com/private")
    }
}
