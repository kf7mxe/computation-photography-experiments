package com.kf7mxe.prescent.sdk

import com.lightningkite.lightningserver.db.*
import kotlinx.serialization.builtins.*
import kotlin.time.Duration.Companion.minutes

open class CachedApi(
	val uncached: Api,
	defaultRefreshPolicy: RefreshPolicy = RefreshPolicy.maxAge(5.minutes),
) {
	open val appReleases = ModelCache(uncached.appRelease, com.kf7mxe.prescent.AppRelease.serializer(), defaultRefreshPolicy = defaultRefreshPolicy)
	open val users = ModelCache(uncached.user, com.kf7mxe.prescent.User.serializer(), defaultRefreshPolicy = defaultRefreshPolicy)
	open val sessions = ModelCache(uncached.userAuth, com.lightningkite.lightningserver.sessions.Session.serializer(com.kf7mxe.prescent.User.serializer(), com.kf7mxe.prescent.User.ID.serializer()), defaultRefreshPolicy = defaultRefreshPolicy)
	open val totpSecrets = ModelCache(uncached.userAuth.totp, com.lightningkite.lightningserver.sessions.TotpSecret.serializer(), defaultRefreshPolicy = defaultRefreshPolicy)
	open val passwordSecrets = ModelCache(uncached.userAuth.password, com.lightningkite.lightningserver.sessions.PasswordSecret.serializer(), defaultRefreshPolicy = defaultRefreshPolicy)
	open val fcmTokens = ModelCache(uncached.fcmToken, com.kf7mxe.prescent.FcmToken.serializer(), defaultRefreshPolicy = defaultRefreshPolicy)
	open val organizations = ModelCache(uncached.organization, com.kf7mxe.prescent.Organization.serializer(), defaultRefreshPolicy = defaultRefreshPolicy)
	open val memberships = ModelCache(uncached.membership, com.kf7mxe.prescent.Membership.serializer(), defaultRefreshPolicy = defaultRefreshPolicy)
}
