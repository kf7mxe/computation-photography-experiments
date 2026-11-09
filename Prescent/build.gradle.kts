
plugins {
    alias(libs.plugins.kotlinJvm) apply false
    alias(libs.plugins.kotlinMultiplatform) apply false
    alias(libs.plugins.androidApp) apply false
    alias(libs.plugins.androidLibrary) apply false
    alias(libs.plugins.graalVmNative) apply false
    alias(libs.plugins.shadow) apply false
    alias(libs.plugins.kotlinCocoapods) apply false
}

buildscript {
    repositories {
        mavenLocal()
        maven("https://lightningkite-maven.s3.us-west-2.amazonaws.com")
        google()
        mavenCentral()
    }
}

allprojects {
    group = "com.kf7mxe.prescent"
    repositories {
        mavenLocal()
        maven("https://lightningkite-maven.s3.us-west-2.amazonaws.com")
        google()
        mavenCentral()
    }
    // The Lightning Server / KiteUI artifacts pin older service-abstractions prereleases
    // (e.g. media-shared -> files:102, kiteui -> telemetry-shared:129); align the whole
    // group to the requested version so no module mixes prereleases (duplicate classes).
    configurations.all {
        resolutionStrategy.eachDependency {
            if (requested.group == "com.lightningkite.services") {
                useVersion(libs.versions.serviceAbstractions.get())
            }
        }
    }
}
